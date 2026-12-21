"""Compute backends and portability layer.

Only the CPU and CUDA backends are implemented and tested in LOOM Micro v0.1.
The other backends (Vulkan, Metal, ARM64, WebGPU, WASM) are *declared* so the
rest of the codebase can target a stable interface, but they raise
``BackendNotImplemented`` until implemented. Nothing here pretends those
targets work yet; see docs/PORTABILITY.md for the plan.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import torch


class BackendNotImplemented(NotImplementedError):
    """Raised when a declared-but-not-yet-implemented backend is requested."""


class BackendUnavailable(RuntimeError):
    """Raised when an implemented backend is not usable on this machine."""


@dataclass(frozen=True)
class BackendInfo:
    name: str
    device_type: str
    implemented: bool
    notes: str


@runtime_checkable
class Backend(Protocol):
    info: BackendInfo

    def is_available(self) -> bool: ...

    def device(self) -> torch.device: ...


class _BaseBackend:
    info: BackendInfo

    def is_available(self) -> bool:
        return self.info.implemented

    def device(self) -> torch.device:
        raise NotImplementedError


class CpuBackend(_BaseBackend):
    info = BackendInfo("cpu", "cpu", True, "Reference PyTorch CPU backend.")

    def is_available(self) -> bool:
        return True

    def device(self) -> torch.device:
        return torch.device("cpu")


class CudaBackend(_BaseBackend):
    info = BackendInfo("cuda", "cuda", True, "PyTorch CUDA backend (bf16 autocast on sm_120+).")

    def is_available(self) -> bool:
        return bool(torch.cuda.is_available())

    def device(self) -> torch.device:
        if not self.is_available():
            raise BackendUnavailable("CUDA requested but torch.cuda.is_available() is False")
        return torch.device("cuda")


class _PlannedBackend(_BaseBackend):
    def __init__(self, info: BackendInfo, plan: str) -> None:
        self.info = info
        self._plan = plan

    def is_available(self) -> bool:
        return False

    def device(self) -> torch.device:
        raise BackendNotImplemented(
            f"Backend {self.info.name!r} is planned but not implemented in LOOM Micro v0.1. "
            f"Plan: {self._plan}"
        )


def _planned(name: str, device_type: str, plan: str) -> _PlannedBackend:
    return _PlannedBackend(BackendInfo(name, device_type, False, plan), plan)


_BACKENDS: dict[str, Backend] = {
    "cpu": CpuBackend(),
    "cuda": CudaBackend(),
    "vulkan": _planned(
        "vulkan", "vulkan",
        "native/C++ or Kompute/candle-vulkan runtime; reuse safetensors expert files and int8/int4 codecs",
    ),
    "metal": _planned(
        "metal", "mps",
        "Metal Performance Shaders / MLX port; immutable shared expert weights, LRU streaming unchanged",
    ),
    "arm64": _planned(
        "arm64", "cpu",
        "portable C/C++ or Rust kernels (NEON/i8mm) behind the same Backend protocol; no CUDA dependency",
    ),
    "webgpu": _planned(
        "webgpu", "webgpu",
        "WGSL compute shaders; sharded expert blobs fetched from IndexedDB/Cache Storage or HTTP range requests",
    ),
    "wasm": _planned(
        "wasm", "wasm",
        "WASM SIMD128 build of the portable CPU kernels; WASI for local expert files, browser for HTTP range loads",
    ),
}


def list_backends() -> dict[str, BackendInfo]:
    """Return information about every declared backend (implemented or not)."""
    return {name: backend.info for name, backend in _BACKENDS.items()}


def get_backend(name: str) -> Backend:
    """Return a backend by name. ``auto`` picks CUDA when available, else CPU."""
    if name == "auto":
        return _BACKENDS["cuda" if torch.cuda.is_available() else "cpu"]
    if name not in _BACKENDS:
        raise KeyError(f"Unknown backend {name!r}; declared: {sorted(_BACKENDS)}")
    return _BACKENDS[name]


def resolve_device(requested: str | torch.device = "auto") -> torch.device:
    """Resolve a requested device string to a concrete torch device.

    ``auto`` chooses CUDA when available, otherwise CPU. Requesting a planned
    backend name raises ``BackendNotImplemented`` through the backend layer.
    """
    if isinstance(requested, torch.device):
        if requested.type == "cuda" and not torch.cuda.is_available():
            raise BackendUnavailable("CUDA device requested but CUDA is not available")
        if requested.type not in {"cpu", "cuda"}:
            raise BackendNotImplemented(f"Device type {requested.type!r} is not implemented")
        return requested

    req = requested.lower()
    if req == "auto":
        return get_backend("auto").device()
    if req.startswith("cuda"):
        return get_backend("cuda").device()
    if req == "cpu":
        return get_backend("cpu").device()
    if req in _BACKENDS:
        # Planned backend: device() raises BackendNotImplemented with the plan.
        return _BACKENDS[req].device()
    raise KeyError(f"Unknown device/backend {requested!r}")
