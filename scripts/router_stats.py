#!/usr/bin/env python
"""Measure per-layer expert routing statistics of a trained checkpoint.

Runs a fixed validation batch through the resident model and reports, for each
MoE layer: number of active experts (tokens routed), min/max assignment counts,
entropy of the expert-usage distribution, and the router probability entropy.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loom.checkpoint import load_checkpoint
from loom.config import LoomConfig
from loom.memory import select_device
from loom.model import LoomForCausalLM
from loom.training.data import TokenDataset, make_generator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--batches", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", default="benchmarks/results/routing_stats.json")
    args = parser.parse_args()

    device = select_device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, map_location="cpu")
    config = LoomConfig.from_dict(checkpoint["extra"]["model_config"])
    if not config.use_moe:
        raise SystemExit("Checkpoint has no MoE layers")
    model = LoomForCausalLM(config)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    dataset = TokenDataset(args.data, seq_len=args.seq_len)

    totals = {layer_idx: torch.zeros(config.n_experts, dtype=torch.long) for layer_idx, _ in model.moe_modules()}
    with torch.no_grad():
        for i in range(args.batches):
            generator = make_generator(950_000_000 + i, args.seed)
            x, _ = dataset.batch("val", args.batch_size, args.seq_len, generator)
            model(x.to(device))
            for layer_idx, stats in model.router_stats().items():
                totals[layer_idx] += stats["expert_slot_counts"].long()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    per_layer = []
    for layer_idx, counts in totals.items():
        # Each forward's stats cover one batch; totals sums the recorded counts.
        c = counts.float()
        total_slots = float(c.sum())
        p = c / max(1.0, total_slots)
        nz = p[p > 0]
        entropy = float(-(nz * nz.log()).sum().item())
        active = int((c > 0).sum().item())
        per_layer.append(
            {
                "layer": layer_idx,
                "expert_assignments": [int(v) for v in c.tolist()],
                "active_experts": active,
                "max_over_min": float(c.max() / c.min()) if float(c.min()) > 0 else None,
                "usage_entropy_nats": entropy,
                "usage_entropy_frac": entropy / float(torch.log(torch.tensor(float(config.n_experts))).item()),
            }
        )
    payload = {
        "checkpoint": str(args.checkpoint),
        "step": int(checkpoint["step"]),
        "device": str(device),
        "tokens_per_batch": args.batch_size * args.seq_len,
        "batches": args.batches,
        "top_k": config.top_k,
        "per_layer": per_layer,
        "mean_active_experts": sum(x["active_experts"] for x in per_layer) / len(per_layer),
        "mean_usage_entropy_frac": sum(x["usage_entropy_frac"] for x in per_layer) / len(per_layer),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in per_layer:
        print(
            f"layer {row['layer']}: active={row['active_experts']}/{config.n_experts} "
            f"entropy_frac={row['usage_entropy_frac']:.3f} max/min={row['max_over_min']} "
            f"counts={row['expert_assignments']}"
        )
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
