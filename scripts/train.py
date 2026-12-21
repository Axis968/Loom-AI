#!/usr/bin/env python
"""Train a LOOM model from a YAML config, with resumable checkpoints and a final sample."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loom.checkpoint import load_checkpoint
from loom.config import LoomConfig
from loom.generate import generate_text
from loom.model import LoomForCausalLM
from loom.tokenizer import LoomTokenizer
from loom.training.data import TokenDataset
from loom.training.trainer import Trainer, TrainConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="YAML with 'model' and 'train' mappings")
    parser.add_argument("--data", default="data/processed/tokens.bin")
    parser.add_argument("--tokenizer", default="data/processed/tokenizer.json")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--resume", default=None, help="checkpoint path to resume from")
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="early stop; LR schedule keeps --steps horizon")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    parser.add_argument("--eval-batches", type=int, default=None)
    parser.add_argument("--save-interval", type=int, default=None)
    parser.add_argument("--log-interval", type=int, default=None)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--keep-step-checkpoints", action="store_true")
    parser.add_argument("--prompt", default="Le petit chat")
    parser.add_argument("--sample-tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=1337)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    raw = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    model_config = LoomConfig.from_dict(raw.get("model", {}))
    train_overrides = raw.get("train", {})

    if args.tokenizer:
        tokenizer = LoomTokenizer.load(args.tokenizer)
        model_config = model_config.replace(
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.pad_token_id,
            bos_token_id=tokenizer.bos_token_id,
            eos_token_id=tokenizer.eos_token_id,
            unk_token_id=tokenizer.unk_token_id,
        )
    else:
        tokenizer = None

    train_dict = dict(train_overrides)
    if args.out_dir is not None:
        train_dict["out_dir"] = args.out_dir
    if args.resume is not None:
        train_dict["resume"] = args.resume
    cli_overrides = {
        "total_steps": args.steps,
        "max_steps": args.max_steps,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "device": args.device,
        "eval_interval": args.eval_interval,
        "eval_batches": args.eval_batches,
        "save_interval": args.save_interval,
        "log_interval": args.log_interval,
    }
    for key, value in cli_overrides.items():
        if value is not None:
            train_dict[key] = value
    if args.no_amp:
        train_dict["amp"] = False
    if args.keep_step_checkpoints:
        train_dict["keep_step_checkpoints"] = True
    train_config = TrainConfig.from_dict(train_dict)

    dataset = TokenDataset(args.data, seq_len=train_config.seq_len)
    model = LoomForCausalLM(model_config)
    trainer = Trainer(model, dataset, train_config)

    out_dir = Path(train_config.out_dir)
    run_meta = {
        "config_file": str(args.config),
        "model_config": model_config.to_dict(),
        "train_config": train_config.to_dict(),
        "data": args.data,
        "tokenizer": args.tokenizer,
        "command": " ".join(sys.argv),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run_config.json").write_text(
        json.dumps(run_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary = trainer.train()
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if tokenizer is not None:
        checkpoint = load_checkpoint(summary["latest_checkpoint"], map_location=trainer.device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        sample = generate_text(
            model,
            tokenizer,
            prompt=args.prompt,
            max_new_tokens=args.sample_tokens,
            temperature=0.8,
            top_k=40,
            top_p=0.9,
            seed=train_config.seed,
        )
        (out_dir / "sample.txt").write_text(sample, encoding="utf-8")
        print("\n--- generated sample (own weights only) ---\n" + sample + "\n--- end sample ---")


if __name__ == "__main__":
    main()
