#!/usr/bin/env python3
"""Compare weights-only generations on a caller-supplied public development split."""
import argparse
import json
import re
from pathlib import Path
import torch

from train import EOS, collect, dedup, generate, load_model, mean_loss, row


def normalized(text):
    return re.sub(r"[^\w]+", " ", text.casefold()).strip()


def evaluate(base_path, candidate_path, dev_path, budget):
    original, old_vocab, old_meta = load_model(base_path, release=True)
    candidate, new_vocab, new_meta = load_model(candidate_path)
    examples = dedup(collect([dev_path]))
    if not examples:
        raise ValueError("Nothing to evaluate")
    if len(examples) != len(collect([dev_path])):
        raise ValueError("Duplicate development prompts")
    comparable = []
    for h, answer, _, _ in examples:
        old_row = row(h, answer, old_vocab)
        new_row = row(h, answer, new_vocab)
        if old_row is not None and new_row is not None:
            comparable.append((old_row, new_row))

    summary = {
        "split": "development", "scoring": "normalized exact text (not semantic judgment)",
        "examples": len(examples), "teacher_forced_examples_in_both_vocabularies": len(comparable),
        "decoding": {"strategy": "greedy", "max_new_tokens": budget},
    }
    for i, (name, model, vocab, meta) in enumerate((
        ("base", original, old_vocab, old_meta), ("candidate", candidate, new_vocab, new_meta)
    )):
        exact = empty = capped = 0
        for history, expected, _, _ in examples:
            text, ids = generate(model, vocab, history, budget)
            exact += normalized(text) == normalized(expected)
            empty += not text.strip()
            capped += not ids or ids[-1] != EOS
        summary[name] = {
            "weights_sha256": meta["weights_sha256"], "exact": exact,
            "empty": empty, "token_limit": capped,
            "nll_on_jointly_representable_targets": mean_loss(model, [r[i] for r in comparable]),
        }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--dev", required=True, type=Path, help="Local development JSONL; not a blind set")
    parser.add_argument("--max-new-tokens", default=40, type=int)
    parser.add_argument("--out", type=Path, help="Optional new JSON file containing aggregate scores only")
    args = parser.parse_args()
    if not 1 <= args.max_new_tokens <= 128:
        parser.error("--max-new-tokens must be between 1 and 128")
    torch.set_num_threads(2)
    result = evaluate(args.base,args.candidate,args.dev,args.max_new_tokens)
    text = json.dumps(result,ensure_ascii=False,indent=2)+"\n"
    if args.out:
        with args.out.open("x", encoding="utf-8") as f:
            f.write(text)
    print(text,end="")


if __name__=="__main__":
    main()
