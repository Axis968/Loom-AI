#!/usr/bin/env python
"""Reproducible benchmark: LOOM Micro MoE vs dense baselines (iso-active / iso-total).

Measures parameter counts, forward latency, training-step latency and peak
device memory on CPU or CUDA with fixed seeds and fixed shapes. Results are
written as JSON so they can be re-run and compared (see docs/BENCHMARKS.md).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loom.memory import select_device
from loom.model import (
    LoomForCausalLM,
    count_parameters,
    count_parameters_by_kind,
    estimate_active_parameters,
)
from loom.presets import get_preset


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def git_commit() -> str | None:
    git = shutil.which("git")
    if git is None:
        for candidate in (r"C:\Program Files\Git\cmd\git.exe", "/usr/bin/git"):
            if Path(candidate).is_file():
                git = candidate
                break
    if git is None:
        return None
    try:
        result = subprocess.run(
            [git, "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5
        )
        return result.stdout.strip() or None
    except Exception:
        return None


def autocast_ctx(enabled: bool, device: torch.device):
    if enabled and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def router_summary(model: LoomForCausalLM) -> dict:
    per_layer = []
    for layer_idx, _ in model.moe_modules():
        stats = model.router_stats()[layer_idx]
        if stats is None:
            continue
        counts = stats["expert_slot_counts"].float()
        total = float(counts.sum().item())
        probs = counts / max(1.0, total)
        entropy = float(-(probs[probs > 0] * probs[probs > 0].log()).sum().item())
        min_count = float(counts.min().item())
        max_count = float(counts.max().item())
        per_layer.append(
            {
                "layer": layer_idx,
                "active_experts": int(stats["active_experts"]),
                "n_experts": int(counts.numel()),
                "max_over_min": (max_count / min_count) if min_count > 0 else None,
                "entropy_nats": entropy,
            }
        )
    if not per_layer:
        return {}
    return {
        "moe_layers": len(per_layer),
        "mean_active_experts": sum(x["active_experts"] for x in per_layer) / len(per_layer),
        "n_experts": per_layer[0]["n_experts"],
        "mean_max_over_min": (
            sum(x["max_over_min"] for x in per_layer if x["max_over_min"] is not None)
            / max(1, sum(1 for x in per_layer if x["max_over_min"] is not None))
        ),
        "mean_entropy_nats": sum(x["entropy_nats"] for x in per_layer) / len(per_layer),
        "per_layer": per_layer,
    }


def benchmark_preset(preset: str, args, device: torch.device) -> dict:
    config = get_preset(preset)
    torch.manual_seed(args.seed)
    model = LoomForCausalLM(config)
    total_params = count_parameters(model)
    active_params = estimate_active_parameters(config)
    breakdown = count_parameters_by_kind(model)
    model.to(device)
    model.eval()

    torch.manual_seed(args.seed + 1)
    x = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=device)
    y = torch.randint(0, config.vocab_size, (args.batch_size, args.seq_len), device=device)

    # ----------------------------- inference timing
    with torch.no_grad(), autocast_ctx(args.amp, device):
        for _ in range(args.warmup):
            model(x)
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(args.iters):
            model(x)
        sync(device)
        infer_seconds = (time.perf_counter() - start) / args.iters
    infer_peak = (
        int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
    )
    routing = router_summary(model)
    tokens = args.batch_size * args.seq_len

    result = {
        "preset": preset,
        "config": config.to_dict(),
        "total_params": total_params,
        "active_params": active_params,
        "active_ratio": active_params / total_params,
        "param_breakdown": breakdown,
        "inference": {
            "avg_seconds": infer_seconds,
            "tokens_per_sec": tokens / infer_seconds,
            "peak_device_bytes": infer_peak,
        },
        "routing": routing,
    }

    # ----------------------------- training step timing
    if args.train_iters > 0:
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)

        def train_step() -> None:
            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx(args.amp, device):
                out = model(x, y)
                out.loss.backward()
            optimizer.step()

        train_step()
        sync(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        for _ in range(args.train_iters):
            train_step()
        sync(device)
        train_seconds = (time.perf_counter() - start) / args.train_iters
        train_peak = (
            int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else None
        )
        result["training"] = {
            "avg_step_seconds": train_seconds,
            "tokens_per_sec": tokens / train_seconds,
            "peak_device_bytes": train_peak,
        }
        optimizer.zero_grad(set_to_none=True)
        del optimizer

    del model, x, y
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--presets",
        nargs="+",
        default=["micro_moe", "micro_dense_iso_active", "micro_dense_iso_total"],
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=6)
    parser.add_argument("--train-iters", type=int, default=3)
    parser.add_argument("--amp", action="store_true", help="bf16 autocast on CUDA")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--out", default="benchmarks/results/bench.json")
    args = parser.parse_args()

    torch.set_num_threads(max(1, torch.get_num_threads()))
    device = select_device(args.device)
    env = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
        "device_properties": (
            {
                "name": torch.cuda.get_device_name(device),
                "total_memory_bytes": int(torch.cuda.get_device_properties(device).total_memory),
                "major": int(torch.cuda.get_device_properties(device).major),
                "minor": int(torch.cuda.get_device_properties(device).minor),
            }
            if device.type == "cuda"
            else None
        ),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_threads": torch.get_num_threads(),
        "git_commit": git_commit(),
    }
    print(json.dumps(env, indent=2), flush=True)

    results = []
    for preset in args.presets:
        print(f"--- benchmarking {preset} on {device} ---", flush=True)
        result = benchmark_preset(preset, args, device)
        results.append(result)
        print(
            f"{preset}: total={result['total_params']/1e6:.2f}M "
            f"active={result['active_params']/1e6:.2f}M "
            f"infer={result['inference']['avg_seconds']*1000:.1f} ms "
            f"({result['inference']['tokens_per_sec']:.0f} tok/s)"
            + (
                f" train={result['training']['avg_step_seconds']*1000:.1f} ms"
                if "training" in result
                else ""
            ),
            flush=True,
        )

    payload = {
        "environment": env,
        "setup": {
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "warmup": args.warmup,
            "iters": args.iters,
            "train_iters": args.train_iters,
            "amp_bf16": args.amp,
            "seed": args.seed,
        },
        "results": results,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
