#!/usr/bin/env python
"""Export a LOOM checkpoint to an ExpertStore and validate streaming inference.

Steps:
1. Load a resident checkpoint.
2. Write shared weights + one safetensors file per expert (optionally quantized).
3. Reload as a streaming model, compare logits/loss against the resident model.
4. Optionally generate text with the streamed model and report cache statistics.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loom.checkpoint import load_checkpoint
from loom.config import LoomConfig
from loom.generate import generate, generate_text
from loom.memory import ExpertCache, select_device
from loom.model import LoomForCausalLM, load_streaming_model
from loom.streaming import ExpertStore
from loom.tokenizer import LoomTokenizer

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--quant-bits", choices=["none", "8", "4"], default="none")
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--store-dtype", choices=list(DTYPES), default="float32")
    parser.add_argument("--cache-dtype", choices=list(DTYPES), default="float32")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-bytes", type=int, default=None)
    parser.add_argument("--max-entries", type=int, default=None)
    parser.add_argument("--tokenizer", default=None)
    parser.add_argument("--prompt", default="Le petit chat")
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--verify-batches", type=int, default=2)
    parser.add_argument("--skip-generation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    model_config = LoomConfig.from_dict(checkpoint["extra"]["model_config"])
    resident = LoomForCausalLM(model_config)
    resident.load_state_dict(checkpoint["model_state"])
    resident.eval()

    quant_bits = None if args.quant_bits == "none" else int(args.quant_bits)
    store_root = out_dir / "store"
    t0 = time.perf_counter()
    store = ExpertStore.save_from_model(
        resident,
        store_root,
        quant_bits=quant_bits,
        group_size=args.group_size,
        dtype=DTYPES[args.store_dtype],
    )
    export_seconds = time.perf_counter() - t0

    device = select_device(args.device)
    cache_dtype = DTYPES[args.cache_dtype]
    cache = ExpertCache(
        store,
        device=device,
        dtype=cache_dtype,
        max_bytes=args.max_bytes,
        max_entries=args.max_entries,
    )
    t0 = time.perf_counter()
    streaming = load_streaming_model(store, cache, dtype=cache_dtype, device=device)
    load_seconds = time.perf_counter() - t0

    # Numerical parity between resident (fp32 CPU reference) and streaming model.
    torch.manual_seed(1234)
    n_tokens = args.batch_size * args.seq_len * args.verify_batches
    max_logit_diff = 0.0
    logit_diff_sum = 0.0
    loss_diff = 0.0
    with torch.no_grad():
        for batch_idx in range(args.verify_batches):
            ids = torch.randint(0, model_config.vocab_size, (args.batch_size, args.seq_len))
            targets = torch.randint(0, model_config.vocab_size, (args.batch_size, args.seq_len))
            ref = resident(ids, targets)
            got = streaming(ids.to(device), targets.to(device))
            diff = (got.logits.cpu().float() - ref.logits.float()).abs()
            max_logit_diff = max(max_logit_diff, float(diff.max().item()))
            logit_diff_sum += float(diff.sum().item())
            loss_diff = max(loss_diff, float((got.loss.cpu().float() - ref.loss.float()).abs().item()))
            del ref, got, diff
    parity = {
        "batches": args.verify_batches,
        "tokens": n_tokens,
        "max_abs_logit_diff": max_logit_diff,
        "mean_abs_logit_diff": logit_diff_sum / max(1, n_tokens * model_config.vocab_size),
        "max_abs_loss_diff": loss_diff,
    }

    generation: dict = {}
    tokenizer = LoomTokenizer.load(args.tokenizer) if args.tokenizer else None
    if tokenizer is not None and not args.skip_generation:
        prompt_ids = [model_config.bos_token_id] + tokenizer.encode(args.prompt)
        t0 = time.perf_counter()
        stream_ids = generate(
            streaming,
            prompt_ids,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            seed=args.seed,
            device=device,
        )
        stream_seconds = time.perf_counter() - t0
        generated_tokens = len(stream_ids) - len(prompt_ids)
        generation = {
            "prompt": args.prompt,
            "temperature": args.temperature,
            "max_new_tokens": args.max_new_tokens,
            "generated_tokens": generated_tokens,
            "seconds": stream_seconds,
            "tokens_per_sec": generated_tokens / max(1e-9, stream_seconds),
            "text": tokenizer.decode(stream_ids),
            "model": "streaming",
        }
        if args.temperature <= 0:
            resident_ids = generate(
                resident,
                prompt_ids,
                max_new_tokens=args.max_new_tokens,
                temperature=0.0,
                seed=args.seed,
                device="cpu",
            )
            generation["matches_resident_greedy"] = resident_ids == stream_ids

    stats = cache.stats()
    store_bytes = sum(path.stat().st_size for path in store_root.rglob("*") if path.is_file())
    file_sizes = [store.expert_file_size(layer, e) for layer in store.manifest["layers"] for e in range(store.manifest["layers"][layer]["num_experts"])]
    report = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint["step"]),
        "model": {
            "total_params": sum(p.numel() for p in resident.parameters()),
            "quant_bits": store.quant_bits,
            "store_dtype": store.dtype_name,
            "num_experts": store.total_experts(),
            "expert_files": len(file_sizes),
            "store_bytes": store_bytes,
            "bytes_per_expert_min": min(file_sizes),
            "bytes_per_expert_max": max(file_sizes),
            "bytes_per_expert_avg": sum(file_sizes) / len(file_sizes),
            "export_seconds": export_seconds,
        },
        "device": str(device),
        "cache_dtype": str(cache_dtype).replace("torch.", ""),
        "load_seconds": load_seconds,
        "parity": parity,
        "cache": stats,
        "generation": generation,
    }
    (out_dir / "export_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
