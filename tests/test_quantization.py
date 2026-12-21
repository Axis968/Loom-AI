from __future__ import annotations

import torch

from loom.quantization import (
    dequantize_expert_state_dict,
    dequantize_weight,
    quantize_expert_state_dict,
    quantize_weight,
    quantization_error,
)


def test_int8_quantization_error_bound_and_savings():
    torch.manual_seed(0)
    w = torch.randn(64, 256)
    payload = quantize_weight(w, bits=8, group_size=64)
    restored = dequantize_weight(payload)
    assert payload["qweight"].dtype == torch.int8
    assert restored.shape == w.shape
    diff = (w - restored).abs().max().item()
    assert diff <= w.abs().max().item() / 127 * 0.5 + 1e-5
    report = quantization_error(w, bits=8, group_size=64)
    assert report["relative_l2_error"] < 0.01
    assert report["compression_ratio"] > 3.5


def test_int4_packed_quantization_and_group_padding():
    torch.manual_seed(1)
    w = torch.randn(32, 130)  # 130 is not a multiple of group_size=32 and is even
    payload = quantize_weight(w, bits=4, group_size=32)
    assert payload["qweight"].dtype == torch.uint8
    assert payload["scales"].shape == (32, 5)  # ceil(130 / 32)
    restored = dequantize_weight(payload, dtype=torch.float32)
    assert restored.shape == w.shape
    max_err = (w - restored).abs().max().item()
    assert max_err <= w.abs().max().item() / 7 * 0.5 + 1e-5
    # For Gaussian weights, group_size=32 and 4 bits: scale=max|w|/7, so the
    # round-trip relative L2 error is around 0.09-0.10 (measured ~0.097).
    report = quantization_error(w, bits=4, group_size=32)
    assert report["relative_l2_error"] < 0.12
    # 130 -> padded to 160 wastes 23% here, so the measured ratio is ~5.17.
    assert report["compression_ratio"] > 5.0
    aligned = quantization_error(torch.randn(32, 128), bits=4, group_size=32)
    assert aligned["compression_ratio"] > 6.0  # measured ~6.36 with scales+shape


def test_quantization_odd_input_dim_and_zeros():
    torch.manual_seed(2)
    w = torch.randn(8, 13)
    payload = quantize_weight(w, bits=4, group_size=16)
    restored = dequantize_weight(payload)
    assert restored.shape == (8, 13)
    zeros = torch.zeros(4, 10)
    payload_zero = quantize_weight(zeros, bits=8, group_size=8)
    assert torch.equal(dequantize_weight(payload_zero), zeros)
    assert torch.isfinite(dequantize_weight(payload_zero)).all()


def test_quantize_expert_state_dict_roundtrip():
    torch.manual_seed(3)
    state = {
        "gate_proj.weight": torch.randn(16, 32),
        "up_proj.weight": torch.randn(16, 32),
        "down_proj.weight": torch.randn(32, 16),
        "some.scale": torch.tensor([1.0, 2.0]),
    }
    for bits in (8, 4):
        qstate = quantize_expert_state_dict(state, bits=bits, group_size=16)
        assert "gate_proj.weight.qweight" in qstate
        assert "gate_proj.weight.scales" in qstate
        assert "gate_proj.weight.shape" in qstate
        assert "some.scale" in qstate
        restored = dequantize_expert_state_dict(qstate, dtype=torch.float32)
        assert set(restored) == set(state)
        for key in ("gate_proj.weight", "up_proj.weight", "down_proj.weight"):
            assert restored[key].shape == state[key].shape
            assert torch.isfinite(restored[key]).all()
            relative = (restored[key] - state[key]).norm() / state[key].norm()
            assert relative < (0.02 if bits == 8 else 0.12)
