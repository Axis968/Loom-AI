#!/usr/bin/env python
"""Progressive quantization sweep on a trained checkpoint.

For each stage (fp32, fp16, int8, int4) the experts are exported to a fresh
ExpertStore and validation cross-entropy is measured through the streaming
runtime, alongside on-disk size and cache statistics.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loom.checkpoint import load_checkpoint
from loom.config import LoomConfig
from loom.memory import ExpertCache, select_device
from loom.model import LoomForCausalLM, load_streaming_model
from loom.streaming import ExpertStore
from loom.training.data import TokenDataset, make_generator

STAGES = [
    {"name": "fp32", "quant_bits": None, "dtype": torch.float32},
    {"name": "fp16", "quant_bits": None, "dtype": torch.float16},
    {"name": "int8", "quant_bits": 8, "dtype": torch.float16},
    {"name": "int4", "quant_bits": 4, "dtype": torch.float16},
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True, help="tokens.bin uint16 token stream")
    parser.add_argument("--out", default="benchmarks/results/quant_sweep.json")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--cache-max-entries", type=int, default=64)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--val-fraction", type=float, default=0.05)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = select_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    model_config = LoomConfig.from_dict(checkpoint["extra"]["model_config"])
    resident = LoomForCausalLM(model_config)
    resident.load_state_dict(checkpoint["model_state"])
    resident.eval()
    dataset = TokenDataset(
        args.data, seq_len=args.seq_len, val_fraction=args.val_fraction
    )

    results = []
    with tempfile.TemporaryDirectory(prefix="loom_quant_") as tmp:
        for stage in STAGES:
            store_dir = Path(tmp) / stage["name"]
            t0 = time.perf_counter()
            store = ExpertStore.save_from_model(
                resident,
                store_dir,
                quant_bits=stage["quant_bits"],
                group_size=args.group_size,
                dtype=stage["dtype"],
            )
            export_seconds = time.perf_counter() - t0
            cache = ExpertCache(
                store,
                device=device,
                dtype=torch.float32,
                max_entries=args.cache_max_entries,
            )
            streaming = load_streaming_model(store, cache, dtype=torch.float32, device=device)
            total_ce = 0.0
            total_loss = 0.0
            t0 = time.perf_counter()
            with torch.no_grad():
                for i in range(args.batches):
                    generator = make_generator(900_000_000 + i, args.seed)
                    x, y = dataset.batch("val", args.batch_size, args.seq_len, generator)
                    out = streaming(x.to(device), y.to(device))
                    total_ce += float(out.ce_loss.detach().cpu().item())
                    total_loss += float(out.loss.detach().cpu().item())
            eval_seconds = time.perf_counter() - t0
            store_bytes = sum(
                p.stat().st_size for p in store_dir.rglob("*") if p.is_file()
            )
            expert_bytes = sum(
                store.expert_file_size(layer, e)
                for layer in store.manifest["layers"]
                for e in range(store.manifest["layers"][layer]["num_experts"])
            )
            mean_ce = total_ce / args.batches
            record = {
                "stage": stage["name"],
                "quant_bits": store.quant_bits,
                "store_dtype": store.dtype_name,
                "store_bytes": store_bytes,
                "expert_bytes": expert_bytes,
                "val_ce_loss": mean_ce,
                "val_loss_with_aux": total_loss / args.batches,
                "val_ppl": float(torch.exp(torch.tensor(min(20.0, mean_ce))).item()),
                "eval_seconds": eval_seconds,
                "export_seconds": export_seconds,
                "cache": cache.stats(),
            }
            results.append(record)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            del streaming, cache
            if device.type == "cuda":
                torch.cuda.empty_cache()

    baseline = results[0]
    for record in results:
        record["expert_bytes_vs_fp32"] = record["expert_bytes"] / baseline["expert_bytes"]
        record["val_ce_delta_vs_fp32"] = record["val_ce_loss"] - baseline["val_ce_loss"]

    payload = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint["step"]),
        "device": str(device),
        "setup": {
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "batches": args.batches,
            "group_size": args.group_size,
            "cache_max_entries": args.cache_max_entries,
            "seed": args.seed,
            "val_fraction": args.val_fraction,
        },
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
