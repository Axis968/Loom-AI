"""Byte-level BPE tokenizer for LOOM models.

Training relies on the Hugging Face ``tokenizers`` library (fast Rust BPE
trainer) wrapped behind a small, stable interface. The trained tokenizer is
saved as a single JSON file and requires no network access at inference.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|unk|>"]


class LoomTokenizer:
    def __init__(self, backend: Tokenizer) -> None:
        self._backend = backend
        ids = [backend.token_to_id(token) for token in SPECIAL_TOKENS]
        if any(i is None for i in ids):
            raise ValueError("Tokenizer is missing one of LOOM's special tokens")
        self.pad_token_id, self.bos_token_id, self.eos_token_id, self.unk_token_id = ids

    @property
    def vocab_size(self) -> int:
        return self._backend.get_vocab_size()

    @classmethod
    def train(
        cls,
        files: Sequence[str | Path],
        vocab_size: int = 4096,
        min_frequency: int = 2,
    ) -> "LoomTokenizer":
        file_list = [str(Path(f)) for f in files]
        for path in file_list:
            if not Path(path).is_file():
                raise FileNotFoundError(path)
        if vocab_size < 256 + len(SPECIAL_TOKENS):
            raise ValueError("vocab_size must be >= 260 for a byte-level tokenizer")
        backend = Tokenizer(models.BPE(unk_token="<|unk|>"))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            min_frequency=min_frequency,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        backend.train(file_list, trainer)
        return cls(backend)

    @classmethod
    def load(cls, path: str | Path) -> "LoomTokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._backend.save(str(path))

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._backend.encode(text, add_special_tokens=add_special_tokens).ids)

    def decode(self, ids: Iterable[int], skip_special_tokens: bool = True) -> str:
        return self._backend.decode(
            [int(i) for i in ids], skip_special_tokens=skip_special_tokens
        )
