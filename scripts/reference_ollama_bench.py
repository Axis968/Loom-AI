#!/usr/bin/env python
"""Reference-only runtime benchmark of Qwen3 8B through the local Ollama daemon.

Qwen3 8B is kept *only* as a reference point for hardware efficiency. LOOM
never calls Ollama or any external API at training or inference time.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


def ollama_generate(url: str, model: str, prompt: str, num_predict: int, timeout: float) -> dict:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "think": False,
            "options": {"num_predict": num_predict, "temperature": 0.0, "seed": 0},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        url.rstrip("/") + "/api/generate",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3:8b")
    parser.add_argument("--prompt", default="Explique en une phrase ce qu'est un transformeur.")
    parser.add_argument("--num-predict", type=int, default=64)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument("--out", default="benchmarks/results/qwen3_8b_reference.json")
    args = parser.parse_args()

    runs = []
    for run_idx in range(args.runs):
        start = time.perf_counter()
        payload = ollama_generate(
            args.url, args.model, args.prompt, args.num_predict, args.timeout
        )
        wall_seconds = time.perf_counter() - start
        eval_count = payload.get("eval_count")
        eval_duration_ns = payload.get("eval_duration")
        runs.append(
            {
                "run": run_idx,
                "wall_seconds": wall_seconds,
                "eval_count": eval_count,
                "eval_duration_s": (eval_duration_ns / 1e9) if eval_duration_ns else None,
                "tokens_per_sec_eval": (
                    eval_count / (eval_duration_ns / 1e9)
                    if eval_count and eval_duration_ns
                    else None
                ),
                "total_duration_s": (payload.get("total_duration") or 0) / 1e9,
                "prompt_eval_count": payload.get("prompt_eval_count"),
                "response": payload.get("response"),
                "thinking": payload.get("thinking"),
            }
        )
        print(json.dumps(runs[-1], ensure_ascii=False), flush=True)

    report = {
        "reference": "Qwen3 8B via Ollama (benchmark reference only)",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "url": args.url,
        "model": args.model,
        "prompt": args.prompt,
        "num_predict": args.num_predict,
        "runs": runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
