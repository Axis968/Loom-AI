from __future__ import annotations

import json

import pytest
import torch

from loom.memory import ExpertCache
from loom.model import load_streaming_model
from loom.streaming import STORE_FORMAT, ExpertStore


def _make_streaming(model, root, max_entries=None, max_bytes=None):
    store = ExpertStore.save_from_model(model, root)
    cache = ExpertCache(
        store,
        device="cpu",
        max_bytes=max_bytes if max_bytes is not None else store.expert_loaded_bytes(torch.float32) * store.total_experts(),
        max_entries=max_entries,
    )
    streaming = load_streaming_model(store, cache)
    return store, cache, streaming


def test_store_layout_has_one_file_per_expert(small_model, tmp_path):
    store, cache, streaming = _make_streaming(small_model, tmp_path / "store")
    root = tmp_path / "store"
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["format"] == STORE_FORMAT
    assert manifest["total_experts"] == 8  # 2 MoE layers x 4 experts
    assert set(manifest["layers"]) == {"0", "2"}
    assert (root / "shared.safetensors").is_file()
    expert_files = sorted((root / "experts").glob("*.safetensors"))
    assert len(expert_files) == 8
    for path in expert_files:
        assert path.stat().st_size > 0
    assert store.total_experts() == 8
    loaded = store.load_expert(0, 0)
    assert set(loaded) == {"gate_proj.weight", "up_proj.weight", "down_proj.weight"}
    with pytest.raises(IndexError):
        store.load_expert(0, 99)
    with pytest.raises(KeyError):
        store.load_expert(1, 0)  # layer 1 is dense


def test_streaming_matches_resident_logits(small_model, tmp_path):
    store, cache, streaming = _make_streaming(small_model, tmp_path / "store")
    torch.manual_seed(11)
    ids = torch.randint(0, small_model.config.vocab_size, (2, 16))
    targets = torch.randint(0, small_model.config.vocab_size, (2, 16))
    with torch.no_grad():
        resident_out = small_model(ids, targets)
        stream_out = streaming(ids, targets)
    assert torch.allclose(stream_out.logits, resident_out.logits, atol=1e-5, rtol=1e-4)
    assert torch.allclose(stream_out.loss, resident_out.loss, atol=1e-5)
    stats = cache.stats()
    assert stats["misses"] > 0 and stats["loads"] > 0 and stats["hits"] == 0
    with torch.no_grad():
        streaming(ids)
    stats2 = cache.stats()
    assert stats2["hits"] > 0
    assert stats2["misses"] == stats["misses"]  # all experts still cached


def test_streaming_with_cache_of_size_one_still_matches(small_model, tmp_path):
    store, cache, streaming = _make_streaming(
        small_model, tmp_path / "store", max_bytes=1
    )
    assert cache.capacity == 1
    torch.manual_seed(12)
    ids = torch.randint(0, small_model.config.vocab_size, (2, 12))
    with torch.no_grad():
        expected = small_model(ids).logits
        actual = streaming(ids).logits
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-4)
    stats = cache.stats()
    assert stats["evictions"] > 0
    assert stats["loaded"] == 1
    assert len(cache.loaded_keys()) == 1


def test_lru_eviction_order(small_model, tmp_path):
    store = ExpertStore.save_from_model(small_model, tmp_path / "store")
    cache = ExpertCache(store, device="cpu", max_entries=2)
    assert cache.capacity == 2
    cache.get(0, 0)
    cache.get(0, 1)
    cache.get(0, 0)  # hit, refreshes recency of (0, 0)
    assert cache.hits == 1
    cache.get(0, 2)
    assert cache.evictions == 1
    assert cache.loads == 3
    assert cache.loaded_keys() == [(0, 0), (0, 2)]
    cache.unload_all()
    assert cache.loaded_keys() == []


def test_quantized_stores(small_model, tmp_path):
    torch.manual_seed(13)
    ids = torch.randint(0, small_model.config.vocab_size, (2, 16))
    with torch.no_grad():
        reference = small_model(ids).logits

    store32 = ExpertStore.save_from_model(small_model, tmp_path / "fp32")
    fp32_expert_bytes = store32.expert_file_size(0, 0)

    store8 = ExpertStore.save_from_model(
        small_model, tmp_path / "int8", quant_bits=8, group_size=16
    )
    assert store8.quant_bits == 8
    assert store8.expert_file_size(0, 0) < fp32_expert_bytes
    cache8 = ExpertCache(store8, device="cpu", max_entries=2)
    streaming8 = load_streaming_model(store8, cache8)
    with torch.no_grad():
        logits8 = streaming8(ids).logits
    assert torch.isfinite(logits8).all()
    assert (logits8 - reference).abs().mean().item() < 0.01

    store4 = ExpertStore.save_from_model(
        small_model, tmp_path / "int4", quant_bits=4, group_size=16
    )
    assert store4.quant_bits == 4
    assert store4.expert_file_size(0, 0) < store8.expert_file_size(0, 0)
    cache4 = ExpertCache(store4, device="cpu", max_entries=1)
    streaming4 = load_streaming_model(store4, cache4)
    with torch.no_grad():
        logits4 = streaming4(ids).logits
    assert torch.isfinite(logits4).all()
    assert (logits4 - reference).abs().mean().item() < 0.05

    with pytest.raises(ValueError):
        ExpertStore.save_from_model(small_model, tmp_path / "bad", quant_bits=3)


def test_export_rejects_streaming_model(small_model, tmp_path):
    _, _, streaming = _make_streaming(small_model, tmp_path / "store")
    with pytest.raises(ValueError):
        ExpertStore.save_from_model(streaming, tmp_path / "store2")
