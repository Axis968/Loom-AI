#!/usr/bin/env python
"""Train a byte-level BPE tokenizer and encode raw text files into tokens.bin."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from loom.tokenizer import LoomTokenizer
from loom.training.data import prepare_token_ids


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", nargs="+", required=True, help="raw UTF-8 text files")
    parser.add_argument("--out-dir", default="data/processed")
    parser.add_argument("--vocab-size", type=int, default=4096)
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=None)
    args = parser.parse_args()

    raw_files = [Path(p) for p in args.raw]
    missing = [str(p) for p in raw_files if not p.is_file()]
    if missing:
        parser.error(f"missing raw files: {missing}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = LoomTokenizer.train(
        raw_files, vocab_size=args.vocab_size, min_frequency=args.min_frequency
    )
    tokenizer_path = out_dir / "tokenizer.json"
    tokenizer.save(tokenizer_path)

    tokens_path = out_dir / "tokens.bin"
    n_tokens = prepare_token_ids(
        raw_files,
        tokenizer,
        tokens_path,
        eos_token_id=tokenizer.eos_token_id,
        max_tokens=args.max_tokens,
    )
    meta = {
        "vocab_size": tokenizer.vocab_size,
        "tokens": n_tokens,
        "tokenizer": str(tokenizer_path),
        "tokens_file": str(tokens_path),
        "raw_files": [str(p) for p in raw_files],
        "special_ids": {
            "pad": tokenizer.pad_token_id,
            "bos": tokenizer.bos_token_id,
            "eos": tokenizer.eos_token_id,
            "unk": tokenizer.unk_token_id,
        },
    }
    (out_dir / "data_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
