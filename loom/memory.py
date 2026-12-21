"""Memory accounting and expert cache with automatic RAM/VRAM budget."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import psutil
import torch

from .backends import resolve_device


@dataclass
class MemorySnapshot:
    ram_total_bytes: int
    ram_available_bytes: int
    vram_total_bytes: int
    vram_available_bytes: int
    cuda_available: bool


def query_memory(device: str | torch.device | None = None) -> MemorySnapshot:
    """Snapshot of host RAM (psutil) and, if CUDA is available, free VRAM (torch)."""
    vm = psutil.virtual_memory()
    cuda_available = bool(torch.cuda.is_available())
    vram_total = 0
    vram_free = 0
    if cuda_available:
        try:
            if device is not None and torch.device(device).type == "cuda":
                index = torch.device(device).index
                if index is None:
                    index = torch.cuda.current_device()
            else:
                index = torch.cuda.current_device()
            free, total = torch.cuda.mem_get_info(index)
            vram_free, vram_total = int(free), int(total)
        except Exception:  # pragma: no cover - depends on driver state
            vram_total = vram_free = 0
    return MemorySnapshot(
        ram_total_bytes=int(vm.total),
        ram_available_bytes=int(vm.available),
        vram_total_bytes=vram_total,
        vram_available_bytes=vram_free,
        cuda_available=cuda_available,
    )


def select_device(
    requested: str | torch.device = "auto", min_free_vram_mb: int = 512
) -> torch.device:
    """Choose an execution device.

    ``auto`` selects CUDA only if it is available *and* has at least
    ``min_free_vram_mb`` free; otherwise CPU. Explicit names are delegated to
    :func:`loom.backends.resolve_device` (planned backends raise).
    """
    if isinstance(requested, torch.device) or str(requested).lower() != "auto":
        return resolve_device(requested)
    if torch.cuda.is_available():
        try:
            free, _ = torch.cuda.mem_get_info()
            if free >= min_free_vram_mb * 1024 * 1024:
                return torch.device("cuda")
        except Exception:  # pragma: no cover
            pass
    return torch.device("cpu")


class ExpertCache:
    """LRU cache of expert weight dictionaries loaded from an ExpertStore.

    Capacity is computed automatically from the memory budget:
    ``capacity = floor(budget_bytes / bytes_per_loaded_expert)``, capped by the
    number of experts in the store. When no explicit ``max_bytes`` is given, the
    budget is ``budget_fraction`` of currently available VRAM (CUDA) or RAM (CPU).
    At least one expert is always allowed in cache so a tiny budget degrades to
    streaming from disk instead of deadlocking.
    """

    def __init__(
        self,
        store: Any,
        device: str | torch.device = "cpu",
        dtype: torch.dtype | None = None,
        max_bytes: int | None = None,
        budget_fraction: float = 0.5,
        max_entries: int | None = None,
    ) -> None:
        self.store = store
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA cache requested but CUDA is not available")
        if not (0.0 < budget_fraction <= 1.0):
            raise ValueError("budget_fraction must be in (0, 1]")
        self.dtype = dtype or torch.float32
        self.expert_bytes = max(1, int(store.expert_loaded_bytes(self.dtype)))
        self.budget_fraction = budget_fraction

        if max_bytes is None:
            snapshot = query_memory(self.device)
            available = (
                snapshot.vram_available_bytes
                if self.device.type == "cuda"
                else snapshot.ram_available_bytes
            )
            max_bytes = int(available * budget_fraction)
        self.max_bytes = int(max_bytes)

        total_experts = max(1, int(store.total_experts()))
        capacity = max(1, self.max_bytes // self.expert_bytes)
        if max_entries is not None:
            if max_entries < 1:
                raise ValueError("max_entries must be >= 1")
            capacity = min(capacity, int(max_entries))
        self.capacity = max(1, min(capacity, total_experts))

        self._cache: "OrderedDict[tuple[int, int], dict[str, torch.Tensor]]" = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.loads = 0
        self.evictions = 0

    def get(self, layer_idx: int, expert_id: int) -> dict[str, torch.Tensor]:
        key = (int(layer_idx), int(expert_id))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self.hits += 1
            return cached

        self.misses += 1
        while len(self._cache) >= self.capacity:
            _, evicted = self._cache.popitem(last=False)
            del evicted
            self.evictions += 1

        weights = self.store.load_expert(layer_idx, expert_id, dtype=self.dtype)
        weights = {name: tensor.to(self.device) for name, tensor in weights.items()}
        self._cache[key] = weights
        self.loads += 1
        return weights

    def loaded_keys(self) -> list[tuple[int, int]]:
        return list(self._cache.keys())

    def resident_bytes(self) -> int:
        return len(self._cache) * self.expert_bytes

    def unload_all(self) -> int:
        count = len(self._cache)
        self._cache.clear()
        return count

    def stats(self) -> dict[str, Any]:
        return {
            "capacity": self.capacity,
            "max_bytes": self.max_bytes,
            "expert_bytes": self.expert_bytes,
            "dtype": str(self.dtype).replace("torch.", ""),
            "loaded": len(self._cache),
            "hits": self.hits,
            "misses": self.misses,
            "loads": self.loads,
            "evictions": self.evictions,
            "resident_bytes": self.resident_bytes(),
        }
