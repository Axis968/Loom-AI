from __future__ import annotations

import pytest
import torch

from loom.backends import BackendNotImplemented
from loom.memory import ExpertCache, query_memory, select_device


def test_memory_snapshot_is_consistent():
    snap = query_memory()
    assert snap.ram_total_bytes > 0
    assert 0 < snap.ram_available_bytes <= snap.ram_total_bytes
    assert snap.cuda_available is torch.cuda.is_available()
    if snap.cuda_available:
        assert snap.vram_total_bytes > 0
        assert 0 <= snap.vram_available_bytes <= snap.vram_total_bytes


def test_select_device_cpu_and_planned():
    assert select_device("cpu") == torch.device("cpu")
    auto = select_device("auto")
    assert auto.type in {"cpu", "cuda"}
    with pytest.raises(BackendNotImplemented):
        select_device("webgpu")


def test_cache_capacity_from_budget(small_model, tmp_path):
    from loom.streaming import ExpertStore

    store = ExpertStore.save_from_model(small_model, tmp_path / "store")
    expert_bytes = store.expert_loaded_bytes(torch.float32)
    expected = 3 * small_model.config.d_model * small_model.config.expert_d_ff * 4
    assert expert_bytes == expected
    assert store.total_experts() == 2 * small_model.config.n_experts

    cache = ExpertCache(store, device="cpu", max_bytes=expert_bytes * 2)
    assert cache.capacity == 2
    assert cache.max_bytes == expert_bytes * 2

    tiny = ExpertCache(store, device="cpu", max_bytes=1)
    assert tiny.capacity == 1  # never deadlocks on tiny budgets

    capped = ExpertCache(store, device="cpu", max_bytes=expert_bytes * 100)
    assert capped.capacity == store.total_experts()

    manual = ExpertCache(store, device="cpu", max_bytes=expert_bytes * 5, max_entries=2)
    assert manual.capacity == 2


def test_cache_automatic_budget(small_model, tmp_path):
    from loom.streaming import ExpertStore

    store = ExpertStore.save_from_model(small_model, tmp_path / "store")
    cache = ExpertCache(store, device="cpu", budget_fraction=0.25)
    stats = cache.stats()
    assert stats["max_bytes"] > 0
    assert 1 <= cache.capacity <= store.total_experts()
    assert float(torch.empty((), dtype=torch.float16).element_size()) == 2.0
    assert store.expert_loaded_bytes(torch.float16) == store.expert_loaded_bytes(torch.float32) // 2


def test_bad_cache_arguments(small_model, tmp_path):
    from loom.streaming import ExpertStore

    store = ExpertStore.save_from_model(small_model, tmp_path / "store")
    with pytest.raises(ValueError):
        ExpertCache(store, device="cpu", budget_fraction=0.0)
    with pytest.raises(ValueError):
        ExpertCache(store, device="cpu", max_entries=0)
