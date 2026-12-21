"""Weight-only progressive quantization for streamed experts.

v0.1 implements symmetric group-wise affine quantization of 2D weight matrices
to 8 bits (int8) and 4 bits (two values packed per uint8), plus dequantization.
This reduces expert storage/transfer on disk and in the cache; it is *weight-only*
quantization (activations stay in the compute dtype) and does not rely on custom
INT kernels yet. See docs/ARCHITECTURE.md and docs/DECISIONS.md.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

QUANT_BITS = (4, 8)
GROUP_SIZE_DEFAULT = 64


def _qmax(bits: int) -> int:
    if bits == 8:
        return 127
    if bits == 4:
        return 7  # symmetric range [-7, 7]; stored as offset +8 in 4-bit nibbles
    raise ValueError(f"Unsupported quantization bits: {bits} (supported: {QUANT_BITS})")


def quantize_weight(
    w: torch.Tensor, bits: int = 8, group_size: int = GROUP_SIZE_DEFAULT
) -> dict[str, torch.Tensor]:
    """Quantize a 2D float weight matrix (out_features, in_features).

    Groups are contiguous slices of ``group_size`` along the input dimension,
    each with its own symmetric scale ``max(|w|) / qmax``. Returns tensors on CPU:
    ``qweight`` (int8 for 8-bit, packed uint8 for 4-bit), ``scales`` (float32,
    shape [out, n_groups]) and ``shape`` (int64 [out, in]).
    """
    if bits not in QUANT_BITS:
        raise ValueError(f"Unsupported quantization bits: {bits} (supported: {QUANT_BITS})")
    if w.dim() != 2:
        raise ValueError(f"quantize_weight expects a 2D tensor, got shape {tuple(w.shape)}")
    if group_size < 1:
        raise ValueError("group_size must be >= 1")

    w32 = w.detach().to(device="cpu", dtype=torch.float32).contiguous()
    out_dim, in_dim = w32.shape
    qmax = _qmax(bits)

    pad = (group_size - in_dim % group_size) % group_size
    w_padded = F.pad(w32, (0, pad)) if pad else w32
    groups = w_padded.view(out_dim, -1, group_size)
    max_abs = groups.abs().amax(dim=-1, keepdim=True)
    scales = (max_abs / qmax).clamp_min(1e-12)
    q = torch.round(groups / scales).clamp(-qmax, qmax)
    flat_q = q.reshape(out_dim, -1).to(torch.int16)

    if bits == 8:
        qweight = flat_q.to(torch.int8).contiguous()
    else:
        qpos = (flat_q + 8).to(torch.uint8)
        if qpos.shape[1] % 2 == 1:
            qpos = F.pad(qpos, (0, 1))
        low = qpos[:, 0::2]
        high = qpos[:, 1::2]
        qweight = (low | (high << 4)).contiguous()

    return {
        "qweight": qweight,
        "scales": scales.squeeze(-1).to(torch.float32).contiguous(),
        "shape": torch.tensor([out_dim, in_dim], dtype=torch.int64),
    }


def dequantize_weight(
    payload: dict[str, torch.Tensor], dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Reconstruct a float weight matrix from a quantized payload."""
    qweight = payload["qweight"].detach().cpu()
    scales = payload["scales"].detach().cpu().float()
    shape = payload["shape"].detach().cpu().tolist()
    out_dim, in_dim = int(shape[0]), int(shape[1])

    if qweight.dtype == torch.int8:
        q = qweight.float()
    elif qweight.dtype == torch.uint8:
        low = (qweight & 0x0F).to(torch.int16)
        high = ((qweight >> 4) & 0x0F).to(torch.int16)
        unpacked = torch.stack([low, high], dim=-1).reshape(out_dim, -1)
        q = unpacked.float() - 8.0
    else:
        raise ValueError(f"Unsupported qweight dtype {qweight.dtype}")

    n_groups = scales.shape[1]
    if n_groups == 0 or q.shape[1] % n_groups != 0:
        raise ValueError("Inconsistent quantized payload (qweight/scales shapes)")
    q_groups = q.view(out_dim, n_groups, -1)
    w = (q_groups * scales.unsqueeze(-1)).reshape(out_dim, -1)[:, :in_dim]
    return w.to(dtype)


def quantization_error(
    w: torch.Tensor, bits: int = 8, group_size: int = GROUP_SIZE_DEFAULT
) -> dict[str, float]:
    """Measure round-trip error and storage savings for a single weight matrix."""
    original = w.detach().float().cpu()
    payload = quantize_weight(original, bits=bits, group_size=group_size)
    restored = dequantize_weight(payload, dtype=torch.float32)
    diff = (original - restored).float()
    orig_bytes = original.numel() * 4
    stored_bytes = (
        payload["qweight"].numel() * payload["qweight"].element_size()
        + payload["scales"].numel() * payload["scales"].element_size()
        + payload["shape"].numel() * payload["shape"].element_size()
    )
    return {
        "max_abs_error": float(diff.abs().max().item()),
        "mean_abs_error": float(diff.abs().mean().item()),
        "relative_l2_error": float(diff.norm().item() / original.norm().clamp_min(1e-12).item()),
        "fp32_bytes": float(orig_bytes),
        "quantized_bytes": float(stored_bytes),
        "compression_ratio": float(orig_bytes / max(1, stored_bytes)),
    }


def quantize_expert_state_dict(
    state: dict[str, torch.Tensor],
    bits: int = 8,
    group_size: int = GROUP_SIZE_DEFAULT,
) -> dict[str, torch.Tensor]:
    """Quantize 2D ``*.weight`` tensors of an expert state dict, keep the rest."""
    if bits not in QUANT_BITS:
        raise ValueError(f"Unsupported quantization bits: {bits}")
    out: dict[str, torch.Tensor] = {}
    for key, tensor in state.items():
        if key.endswith(".weight") and tensor.dim() == 2:
            payload = quantize_weight(tensor, bits=bits, group_size=group_size)
            for suffix, value in payload.items():
                out[f"{key}.{suffix}"] = value
        else:
            out[key] = tensor.detach().cpu().contiguous()
    return out


def dequantize_expert_state_dict(
    state: dict[str, torch.Tensor], dtype: torch.dtype = torch.float32
) -> dict[str, torch.Tensor]:
    """Inverse of :func:`quantize_expert_state_dict`."""
    out: dict[str, torch.Tensor] = {}
    for key in state:
        if not key.endswith(".weight.qweight"):
            continue
        base = key[: -len(".qweight")]
        payload = {
            "qweight": state[key],
            "scales": state[base + ".scales"],
            "shape": state[base + ".shape"],
        }
        out[base] = dequantize_weight(payload, dtype=dtype)
    for key, tensor in state.items():
        if key.endswith((".weight.qweight", ".weight.scales", ".weight.shape")):
            continue
        out[key] = tensor.to(dtype=dtype)
    return out
