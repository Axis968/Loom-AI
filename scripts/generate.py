#!/usr/bin/env python
"""Generate text locally from LOOM's own trained weights.

Two sources are supported:

* ``--checkpoint path.pt``: a LOOM checkpoint, loaded as a resident model
  (all experts in RAM/VRAM).
* ``--store path/to/store``: a LOOM ExpertStore directory, loaded as a
  streaming model whose experts stay in independent safetensors files on disk
  and are fetched on demand through the automatic LRU ``ExpertCache``
  (fp32, fp16, int8 or int4 stores).

Text is produced only by LOOM's weights: no Ollama, no external API.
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
from loom.generate import generate
from loom.memory import ExpertCache, select_device
from loom.model import LoomForCausalLM, load_streaming_model
from loom.streaming import ExpertStore
from loom.tokenizer import LoomTokenizer

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--checkpoint", help="chemin d'un checkpoint LOOM (.pt)")
    source.add_argument("--store", help="répertoire d'un ExpertStore (manifest.json + experts/)")
    parser.add_argument("--tokenizer", required=True, help="tokenizer.json entraîné")
    parser.add_argument("--prompt", default="Le petit chat")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--cache-dtype", choices=list(DTYPES), default="float32")
    parser.add_argument("--cache-max-bytes", type=int, default=None)
    parser.add_argument("--cache-entries", type=int, default=None)
    parser.add_argument("--report", default=None, help="écrit un rapport JSON à ce chemin")
    return parser.parse_args()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = parse_args()
    device = select_device(args.device)
    tokenizer = LoomTokenizer.load(args.tokenizer)
    cache = None

    t0 = time.perf_counter()
    if args.checkpoint:
        checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
        config = LoomConfig.from_dict(checkpoint["extra"]["model_config"])
        model = LoomForCausalLM(config)
        model.load_state_dict(checkpoint["model_state"])
        model.to(device).eval()
        step = int(checkpoint.get("step", 0))
        source = {"kind": "checkpoint", "path": str(args.checkpoint), "step": step}
    else:
        store = ExpertStore(args.store)
        config = LoomConfig.from_dict(store.manifest["config"])
        cache_dtype = DTYPES[args.cache_dtype]
        cache = ExpertCache(
            store,
            device=device,
            dtype=cache_dtype,
            max_bytes=args.cache_max_bytes,
            max_entries=args.cache_entries,
        )
        model = load_streaming_model(store, cache, dtype=cache_dtype, device=device)
        source = {
            "kind": "store",
            "path": str(args.store),
            "quant_bits": store.quant_bits,
            "store_dtype": store.dtype_name,
            "num_experts": store.total_experts(),
            "cache_dtype": args.cache_dtype,
        }
    load_seconds = time.perf_counter() - t0

    prompt_ids = ([config.bos_token_id] if config.bos_token_id is not None else []) + (
        tokenizer.encode(args.prompt) if args.prompt else []
    )
    t0 = time.perf_counter()
    output_ids = generate(
        model,
        prompt_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        seed=args.seed,
        device=device,
    )
    seconds = time.perf_counter() - t0
    generated_tokens = len(output_ids) - len(prompt_ids)
    text = tokenizer.decode(output_ids)

    report = {
        "source": source,
        "device": str(device),
        "load_seconds": load_seconds,
        "prompt": args.prompt,
        "prompt_tokens": len(prompt_ids),
        "max_new_tokens": args.max_new_tokens,
        "generated_tokens": generated_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "seed": args.seed,
        "seconds": seconds,
        "tokens_per_sec": generated_tokens / max(1e-9, seconds),
        "text": text,
        "total_params": sum(p.numel() for p in model.parameters()),
    }
    if cache is not None:
        report["cache"] = cache.stats()
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("--- LOOM generation (own weights only) ---")
    print(text)
    print("--- end ---")
    print(
        f"[{source['kind']} | {device} | {generated_tokens} tokens en {seconds:.2f} s "
        f"= {report['tokens_per_sec']:.1f} tok/s]",
        flush=True,
    )
    if cache is not None:
        stats = report["cache"]
        print(
            f"[cache: capacité {stats['capacity']} experts, {stats['loads']} chargements, "
            f"{stats['evictions']} évictions, {stats['hits']} succès, {stats['misses']} défauts]",
            flush=True,
        )


if __name__ == "__main__":
    main()
