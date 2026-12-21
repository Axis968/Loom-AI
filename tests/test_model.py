from __future__ import annotations

import pytest
import torch

from loom.config import LoomConfig
from loom.model import (
    LoomForCausalLM,
    MoE,
    count_parameters,
    estimate_active_parameters,
)
from loom.presets import (
    loom_micro_dense_iso_active,
    loom_micro_dense_iso_total,
    loom_micro_moe,
)


def test_micro_presets_parameter_budget():
    moe = LoomForCausalLM(loom_micro_moe())
    n_moe_total = count_parameters(moe)
    n_moe_active = estimate_active_parameters(moe.config)
    assert 50_000_000 <= n_moe_total <= 150_000_000
    assert n_moe_active < n_moe_total / 2
    assert moe.config.n_moe_layers == 8
    del moe

    dense_total = LoomForCausalLM(loom_micro_dense_iso_total())
    n_dense_total = count_parameters(dense_total)
    assert 50_000_000 <= n_dense_total <= 150_000_000
    assert abs(n_dense_total - n_moe_total) / n_moe_total < 0.01
    assert n_dense_total == estimate_active_parameters(dense_total.config)
    del dense_total

    dense_active = LoomForCausalLM(loom_micro_dense_iso_active())
    n_dense_active = count_parameters(dense_active)
    assert abs(n_dense_active - n_moe_active) / n_moe_active < 0.02
    del dense_active


def test_tiny_forward_shapes_and_losses(small_model: LoomForCausalLM):
    torch.manual_seed(1)
    ids = torch.randint(0, small_model.config.vocab_size, (2, 12))
    targets = torch.randint(0, small_model.config.vocab_size, (2, 12))
    out = small_model(ids, targets)
    assert out.logits.shape == (2, 12, small_model.config.vocab_size)
    assert torch.isfinite(out.logits).all()
    assert out.ce_loss is not None and torch.isfinite(out.ce_loss)
    assert out.aux_loss is not None and out.aux_loss > 0
    assert torch.allclose(out.loss, out.ce_loss + out.aux_loss)


def test_tiny_architecture_topology(small_config: LoomConfig):
    model = LoomForCausalLM(small_config)
    moe_layers = [idx for idx, _ in model.moe_modules()]
    assert moe_layers == [0, 2]  # moe_every=2 -> layers 0 and 2
    assert isinstance(model.blocks[1].ffn, MoE) is False
    assert model.config.n_moe_layers == 2
    assert model.lm_head.weight is model.tok_embeddings.weight


def test_causal_mask_blocks_future_information(small_model: LoomForCausalLM):
    torch.manual_seed(2)
    ids = torch.randint(0, small_model.config.vocab_size, (1, 10))
    modified = ids.clone()
    modified[0, 7] = (modified[0, 7] + 1) % small_model.config.vocab_size
    with torch.no_grad():
        base_logits = small_model(ids).logits
        new_logits = small_model(modified).logits
    # Positions < 7 cannot attend to position 7.
    assert torch.allclose(base_logits[:, :7], new_logits[:, :7], atol=1e-5)
    # Position >= 7 can see the change.
    assert not torch.allclose(base_logits[:, 7:], new_logits[:, 7:], atol=1e-6)


def test_selective_expert_activation(small_model: LoomForCausalLM):
    ids = torch.randint(0, small_model.config.vocab_size, (2, 8))
    counts: dict[tuple[int, int], int] = {}
    handles = []
    for layer_idx, moe in small_model.moe_modules():

        def make_hook(layer, expert):
            def hook(_module, inputs):
                counts[(layer, expert)] = counts.get((layer, expert), 0) + int(inputs[0].shape[0])

            return hook

        for expert_id, expert in enumerate(moe.experts):
            handles.append(expert.register_forward_pre_hook(make_hook(layer_idx, expert_id)))
    try:
        with torch.no_grad():
            small_model(ids)
    finally:
        for handle in handles:
            handle.remove()

    n_tokens = ids.numel()
    for layer_idx, _ in small_model.moe_modules():
        layer_counts = [counts.get((layer_idx, e), 0) for e in range(small_model.config.n_experts)]
        assert sum(layer_counts) == n_tokens * small_model.config.top_k
        assert all(c > 0 for c in layer_counts)
        assert all(c < n_tokens for c in layer_counts)  # no expert sees every token
        stats = small_model.router_stats()[layer_idx]
        assert stats is not None
        assert int(stats["expert_slot_counts"].sum().item()) == n_tokens * small_model.config.top_k
        assert int(stats["active_experts"]) <= small_model.config.n_experts


def test_router_gates_are_normalised_and_trainable(small_model: LoomForCausalLM):
    moe = small_model.blocks[0].ffn
    assert isinstance(moe, MoE)
    x = torch.randn(16, small_model.config.d_model)
    gates, topk_idx, aux = moe.router(x)
    assert gates.shape == (16, small_model.config.top_k)
    assert torch.allclose(gates.sum(dim=-1), torch.ones(16), atol=1e-5)
    assert topk_idx.shape == (16, small_model.config.top_k)

    # The experts of the *last* MoE layer do not feed any router afterwards, so
    # the auxiliary loss alone cannot put gradients on them. (Earlier MoE
    # layers do receive gradients because their outputs change the hidden
    # state seen by later routers.)
    small_model.zero_grad(set_to_none=True)
    out = small_model(torch.randint(0, small_model.config.vocab_size, (1, 6)))
    out.aux_loss.backward()
    router_weight = moe.router.weight
    assert router_weight.grad is not None
    assert torch.isfinite(router_weight.grad).all()
    assert router_weight.grad.abs().sum() > 0
    last_moe = small_model.blocks[-1].ffn
    assert isinstance(last_moe, MoE)
    assert all(p.grad is None for p in last_moe.experts.parameters())


def test_gradients_flow_to_router_and_experts(small_model: LoomForCausalLM):
    small_model.train()
    small_model.zero_grad(set_to_none=True)
    ids = torch.randint(0, small_model.config.vocab_size, (2, 6))
    targets = torch.randint(0, small_model.config.vocab_size, (2, 6))
    out = small_model(ids, targets)
    out.loss.backward()
    for layer_idx, moe in small_model.moe_modules():
        assert moe.router.weight.grad is not None
        assert moe.router.weight.grad.abs().sum() > 0
        assert any(e.down_proj.weight.grad is not None for e in moe.experts)


def test_config_validation_and_roundtrip():
    with pytest.raises(ValueError):
        LoomConfig(d_model=30, n_heads=4)
    with pytest.raises(ValueError):
        LoomConfig(n_experts=2, top_k=3)
    with pytest.raises(ValueError):
        LoomConfig.from_dict({"not_a_field": 1})
    cfg = LoomConfig(vocab_size=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2)
    assert LoomConfig.from_dict(cfg.to_dict()) == cfg
    assert cfg.replace(vocab_size=256).vocab_size == 256


def test_max_seq_len_is_enforced(small_model: LoomForCausalLM):
    ids = torch.randint(0, small_model.config.vocab_size, (1, small_model.config.max_seq_len + 1))
    with pytest.raises(ValueError):
        small_model(ids)
