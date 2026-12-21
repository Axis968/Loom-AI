"""Independent per-expert storage and dynamic loading from disk.

Layout of an ExpertStore directory::

    manifest.json                      format, config, quantization, layer index
    shared.safetensors                 embeddings, attention, norms, routers
    experts/layer_00_expert_00.safetensors
    experts/layer_00_expert_01.safetensors
    ...

Each expert has its own safetensors file, so it can be loaded, evicted and
transferred independently. Safetensors is used for safe, zero-copy-friendly
loading and is portable across Python, Rust, C++ and browser tooling.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file

from .config import LoomConfig
from .model.model import LoomForCausalLM
from .quantization import (
    GROUP_SIZE_DEFAULT,
    QUANT_BITS,
    dequantize_expert_state_dict,
    quantize_expert_state_dict,
)

STORE_FORMAT = "loom-expert-store-v1"


def expert_file_name(layer_idx: int, expert_id: int) -> str:
    return f"experts/layer_{layer_idx:02d}_expert_{expert_id:02d}.safetensors"


class ExpertStore:
    """Read/write access to independently stored shared and expert weights."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"No manifest.json in expert store {self.root}")
        self.manifest: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
        if self.manifest.get("format") != STORE_FORMAT:
            raise ValueError(
                f"Unsupported expert store format {self.manifest.get('format')!r}; "
                f"expected {STORE_FORMAT!r}"
            )
        self.config = LoomConfig.from_dict(self.manifest["config"])
        self.quant_bits = int(self.manifest["quant_bits"])
        self.group_size = int(self.manifest["group_size"])
        self.dtype_name = str(self.manifest["dtype"])

    # ------------------------------------------------------------------ write
    @classmethod
    def save_from_model(
        cls,
        model: LoomForCausalLM,
        root: str | Path,
        quant_bits: int | None = None,
        group_size: int = GROUP_SIZE_DEFAULT,
        dtype: torch.dtype = torch.float32,
    ) -> "ExpertStore":
        """Split a resident model into shared weights + one file per expert.

        ``quant_bits`` may be ``None`` (float storage), 8 or 4 (weight-only
        quantization of expert matrices). ``dtype`` applies to shared weights and
        to non-quantized expert weights.
        """
        if quant_bits is not None and quant_bits not in QUANT_BITS:
            raise ValueError(f"quant_bits must be None or one of {QUANT_BITS}, got {quant_bits}")
        if model._streaming:
            raise ValueError("Cannot export a streaming model; use the resident model.")

        root = Path(root)
        if root.exists():
            shutil.rmtree(root)
        (root / "experts").mkdir(parents=True, exist_ok=True)
        config = model.config

        shared: dict[str, torch.Tensor] = {}
        expert_states: dict[tuple[int, int], dict[str, torch.Tensor]] = {}
        for name, tensor in model.state_dict().items():
            if config.tie_embeddings and name == "lm_head.weight":
                continue  # aliases tok_embeddings.weight; safetensors forbids shared storage
            if ".ffn.experts." in name:
                parts = name.split(".")
                # blocks.<layer>.ffn.experts.<expert>.<submodule>.<weight>
                layer_idx = int(parts[1])
                expert_id = int(parts[4])
                sub_name = ".".join(parts[5:])
                expert_states.setdefault((layer_idx, expert_id), {})[sub_name] = (
                    tensor.detach().to(device="cpu").contiguous()
                )
            else:
                shared[name] = (
                    tensor.detach().to(device="cpu", dtype=dtype).contiguous()
                )

        if not shared:
            raise RuntimeError("No shared weights found to export")
        save_file(shared, str(root / "shared.safetensors"), metadata={"format": STORE_FORMAT})

        layers_manifest: dict[str, Any] = {}
        total_experts = 0
        for layer_idx in range(config.n_layers):
            if not config.is_moe_layer(layer_idx):
                continue
            files: list[str] = []
            numels: list[int] = []
            for expert_id in range(config.n_experts):
                state = expert_states[(layer_idx, expert_id)]
                numels.append(int(sum(t.numel() for t in state.values())))
                if quant_bits is not None:
                    payload = quantize_expert_state_dict(
                        {k: v.float() for k, v in state.items()},
                        bits=quant_bits,
                        group_size=group_size,
                    )
                else:
                    payload = {k: v.to(dtype=dtype).contiguous() for k, v in state.items()}
                rel_path = expert_file_name(layer_idx, expert_id)
                save_file(payload, str(root / rel_path), metadata={"format": STORE_FORMAT})
                files.append(rel_path)
            layers_manifest[str(layer_idx)] = {
                "num_experts": config.n_experts,
                "files": files,
                "numels": numels,
            }
            total_experts += config.n_experts

        manifest = {
            "format": STORE_FORMAT,
            "config": config.to_dict(),
            "dtype": str(dtype).replace("torch.", ""),
            "quant_bits": int(quant_bits) if quant_bits is not None else 0,
            "group_size": int(group_size),
            "shared_file": "shared.safetensors",
            "layers": layers_manifest,
            "total_experts": total_experts,
        }
        (root / "manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return cls(root)

    # ------------------------------------------------------------------- read
    def total_experts(self) -> int:
        return int(self.manifest["total_experts"])

    def _layer_entry(self, layer_idx: int) -> dict[str, Any]:
        key = str(layer_idx)
        if key not in self.manifest["layers"]:
            raise KeyError(f"Layer {layer_idx} has no stored experts")
        return self.manifest["layers"][key]

    def expert_numel(self, layer_idx: int, expert_id: int) -> int:
        return int(self._layer_entry(layer_idx)["numels"][expert_id])

    def expert_loaded_bytes(self, dtype: torch.dtype = torch.float32) -> int:
        """Maximum bytes occupied by one dequantized expert in memory."""
        element_size = torch.empty((), dtype=dtype).element_size()
        largest = 0
        for layer in self.manifest["layers"].values():
            if layer["numels"]:
                largest = max(largest, max(int(n) for n in layer["numels"]))
        return largest * element_size

    def expert_file_size(self, layer_idx: int, expert_id: int) -> int:
        return (self.root / self._layer_entry(layer_idx)["files"][expert_id]).stat().st_size

    def load_shared(self, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
        weights = load_file(str(self.root / self.manifest["shared_file"]), device="cpu")
        if dtype is not None:
            weights = {k: v.to(dtype=dtype) for k, v in weights.items()}
        return weights

    def load_expert(
        self, layer_idx: int, expert_id: int, dtype: torch.dtype = torch.float32
    ) -> dict[str, torch.Tensor]:
        layer = self._layer_entry(layer_idx)
        if not (0 <= expert_id < layer["num_experts"]):
            raise IndexError(f"Expert {expert_id} out of range for layer {layer_idx}")
        path = self.root / layer["files"][expert_id]
        state = load_file(str(path), device="cpu")
        if self.quant_bits:
            return dequantize_expert_state_dict(state, dtype=dtype)
        return {k: v.to(dtype=dtype) for k, v in state.items()}
