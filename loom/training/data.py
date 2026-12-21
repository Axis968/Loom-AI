"""Corpus preparation and deterministic language-modelling batches."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch


def clean_gutenberg(text: str) -> str:
    """Strip Project Gutenberg header/footer leaving the body text."""
    start = text.find("*** START OF")
    if start != -1:
        newline = text.find("\n", start)
        text = text[newline + 1 :] if newline != -1 else text[start:]
    end = text.find("*** END OF")
    if end != -1:
        text = text[:end]
    return text.strip() + "\n"


def prepare_token_ids(
    text_files: Sequence[str | Path],
    tokenizer,
    out_path: str | Path,
    eos_token_id: int,
    max_tokens: int | None = None,
) -> int:
    """Tokenize text files into a flat uint16 token stream on disk."""
    all_ids: list[int] = []
    for path in text_files:
        raw = Path(path).read_text(encoding="utf-8", errors="replace")
        ids = tokenizer.encode(clean_gutenberg(raw))
        all_ids.extend(ids)
        all_ids.append(int(eos_token_id))
        if max_tokens is not None and len(all_ids) >= max_tokens:
            all_ids = all_ids[:max_tokens]
            break
    if tokenizer.vocab_size >= 65536:
        raise ValueError("uint16 token storage requires vocab_size < 65536")
    arr = np.asarray(all_ids, dtype=np.uint16)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arr.tofile(out_path)
    return int(arr.size)


class TokenDataset:
    """Memory-mapped token dataset split into train/validation ranges."""

    def __init__(
        self,
        path: str | Path,
        seq_len: int,
        val_fraction: float = 0.05,
        min_val_tokens: int = 256,
    ) -> None:
        if not (0.0 <= val_fraction < 1.0):
            raise ValueError("val_fraction must be in [0, 1)")
        self.path = Path(path)
        self.seq_len = int(seq_len)
        if self.seq_len < 1:
            raise ValueError("seq_len must be >= 1")
        tokens = np.memmap(self.path, dtype=np.uint16, mode="r")
        total = int(tokens.size)
        min_required = 2 * (self.seq_len + 1)
        if total < min_required:
            raise ValueError(f"Dataset too small: {total} tokens < {min_required}")
        n_val = max(min_val_tokens, int(total * val_fraction))
        n_val = min(n_val, total - 2 * (self.seq_len + 1))
        n_val = max(n_val, self.seq_len + 1)
        self.train_tokens = tokens[: total - n_val]
        self.val_tokens = tokens[total - n_val :]

    def num_tokens(self, split: str = "train") -> int:
        return int(len(self.train_tokens if split == "train" else self.val_tokens))

    def batch(
        self,
        split: str,
        batch_size: int,
        seq_len: int,
        generator: torch.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample a deterministic batch given the supplied CPU generator."""
        if split not in {"train", "val"}:
            raise ValueError("split must be 'train' or 'val'")
        data = self.train_tokens if split == "train" else self.val_tokens
        limit = len(data) - seq_len - 1
        if limit <= 0:
            raise ValueError(f"Split {split!r} has fewer than seq_len+1 tokens")
        starts = torch.randint(0, limit, (batch_size,), generator=generator).tolist()
        xs = np.stack([np.asarray(data[s : s + seq_len], dtype=np.int64) for s in starts])
        ys = np.stack([np.asarray(data[s + 1 : s + 1 + seq_len], dtype=np.int64) for s in starts])
        return torch.from_numpy(xs), torch.from_numpy(ys)


def make_generator(step: int, seed: int) -> torch.Generator:
    """Deterministic CPU generator for a given (seed, step) pair."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed((int(seed) * 1_000_003 + int(step)) % (2**63 - 1))
    return generator
