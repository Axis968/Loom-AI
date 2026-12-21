from __future__ import annotations

import numpy as np
import pytest
import torch

from loom.tokenizer import LoomTokenizer
from loom.training.data import TokenDataset, clean_gutenberg, prepare_token_ids


def test_tokenizer_special_ids_and_roundtrip(tokenizer: LoomTokenizer):
    assert (tokenizer.pad_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.unk_token_id) == (
        0,
        1,
        2,
        3,
    )
    assert tokenizer.vocab_size >= 260
    for text in [
        "Le petit chat dort sur le tapis rouge.",
        "Où est passé le ballon ? L'été à Paris est très agréable !",
        "Les élèves écoutent attentivement la maîtresse.",
        "Chiffres 1234567890 et symboles @#%&*()[]{}",
        "Emoji: 🐈‍⬛ et accents: éèàùçœ«»",
    ]:
        ids = tokenizer.encode(text)
        assert len(ids) > 0
        assert tokenizer.decode(ids) == text


def test_tokenizer_save_load(tokenizer: LoomTokenizer, tmp_path):
    path = tmp_path / "tokenizer.json"
    tokenizer.save(path)
    loaded = LoomTokenizer.load(path)
    text = "Les trois mousquetaires partent pour Londres."
    assert loaded.vocab_size == tokenizer.vocab_size
    assert loaded.encode(text) == tokenizer.encode(text)
    assert loaded.decode(loaded.encode(text)) == text
    assert loaded.pad_token_id == 0 and loaded.bos_token_id == 1


def test_prepare_token_ids_strips_gutenberg_markers(tokenizer: LoomTokenizer, tmp_path):
    raw = (
        "The Project Gutenberg eBook of Test\n"
        "*** START OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "Le vent souffle sur la plage.\n"
        "*** END OF THE PROJECT GUTENBERG EBOOK TEST ***\n"
        "Licence footer that must be removed.\n"
    )
    raw_path = tmp_path / "raw.txt"
    raw_path.write_text(raw, encoding="utf-8")
    cleaned = clean_gutenberg(raw)
    assert "START OF THE PROJECT" not in cleaned
    assert "Licence footer" not in cleaned
    assert cleaned.startswith("Le vent souffle sur la plage.")

    out = tmp_path / "tokens.bin"
    count = prepare_token_ids([raw_path], tokenizer, out, tokenizer.eos_token_id)
    tokens = np.fromfile(out, dtype=np.uint16)
    expected = tokenizer.encode(cleaned) + [tokenizer.eos_token_id]
    assert count == len(expected) == len(tokens)
    assert tokens.tolist() == expected
    assert tokens[-1] == tokenizer.eos_token_id


def test_token_dataset_is_deterministic_and_shifted(tmp_path):
    rng = np.random.default_rng(0)
    tokens = rng.integers(0, 50, size=4000, dtype=np.uint16)
    path = tmp_path / "tokens.bin"
    tokens.tofile(path)
    dataset = TokenDataset(path, seq_len=16, val_fraction=0.1, min_val_tokens=128)
    assert dataset.num_tokens("train") + dataset.num_tokens("val") == len(tokens)
    assert dataset.num_tokens("val") == 400

    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    x1, y1 = dataset.batch("train", 4, 16, g1)
    x2, y2 = dataset.batch("train", 4, 16, g2)
    assert torch.equal(x1, x2) and torch.equal(y1, y2)
    assert x1.shape == (4, 16) and y1.shape == (4, 16)
    # targets are next-token predictions
    assert torch.equal(y1[:, :-1], x1[:, 1:])

    g3 = torch.Generator().manual_seed(124)
    x3, _ = dataset.batch("train", 4, 16, g3)
    assert not torch.equal(x1, x3)

    xv, yv = dataset.batch("val", 2, 16, torch.Generator().manual_seed(5))
    assert xv.shape == (2, 16) and yv.shape == (2, 16)

    with pytest.raises(ValueError):
        dataset.batch("test", 2, 16, torch.Generator().manual_seed(5))
    # Asking for an oversized validation split leaves the minimum train split.
    capped = TokenDataset(path, seq_len=32, min_val_tokens=5000)
    assert capped.num_tokens("train") == 2 * (32 + 1)
    assert capped.num_tokens("val") == 4000 - 2 * (32 + 1)
    tiny = tmp_path / "tiny.bin"
    np.arange(10, dtype=np.uint16).tofile(tiny)
    with pytest.raises(ValueError):
        TokenDataset(tiny, seq_len=16)
