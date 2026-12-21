"""Named LOOM configurations used for tests, training and benchmarks."""

from __future__ import annotations

from .config import LoomConfig


def loom_micro_moe() -> LoomConfig:
    """LOOM Micro v0.1 reference: 8-layer top-2-of-8 MoE, ~73.4M total params.

    Only ~26.3M parameters are active per token (embedding included), which is
    the property the adaptive architecture is built around.
    """
    return LoomConfig()


def loom_micro_dense_iso_active() -> LoomConfig:
    """Dense baseline matched to the MoE *active* parameter count (~26.2M)."""
    return LoomConfig(use_moe=False, d_ff=1280)


def loom_micro_dense_iso_total() -> LoomConfig:
    """Dense baseline matched to the MoE *total* parameter count (~73.4M)."""
    return LoomConfig(use_moe=False, d_ff=5120)


PRESETS = {
    "micro_moe": loom_micro_moe,
    "micro_dense_iso_active": loom_micro_dense_iso_active,
    "micro_dense_iso_total": loom_micro_dense_iso_total,
}


def get_preset(name: str) -> LoomConfig:
    if name not in PRESETS:
        raise KeyError(f"Unknown preset {name!r}; available: {sorted(PRESETS)}")
    return PRESETS[name]()
