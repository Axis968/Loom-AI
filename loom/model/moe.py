"""Mixture-of-Experts routing, selective expert dispatch and streaming expert layers."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from ..config import LoomConfig
from .layers import SwiGLU, swiglu_functional


class TopKRouter(nn.Module):
    """Trainable linear router with top-k gating and a Switch-style aux loss.

    The router logits are always computed in float32. The auxiliary loss is
    ``n_experts * sum_i f_i * P_i`` where ``f_i`` is the fraction of routed
    assignments sent to expert i and ``P_i`` is its mean gate probability. It is
    returned unweighted; ``LoomForCausalLM`` applies ``config.aux_loss_coef``.
    """

    def __init__(self, config: LoomConfig) -> None:
        super().__init__()
        self.n_experts = config.n_experts
        self.top_k = config.top_k
        self.weight = nn.Parameter(torch.empty(self.n_experts, config.d_model))
        nn.init.normal_(self.weight, mean=0.0, std=config.initializer_range)
        self.last_stats: dict[str, Any] | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        flat = x.float()
        logits = F.linear(flat, self.weight.float())
        probs = torch.softmax(logits, dim=-1)
        topk_probs, topk_idx = torch.topk(probs, k=self.top_k, dim=-1)
        gates = topk_probs / topk_probs.sum(dim=-1, keepdim=True).clamp_min(1e-9)

        counts = F.one_hot(topk_idx, num_classes=self.n_experts).sum(dim=1)  # [N, E]
        f = counts.float().mean(dim=0) / self.top_k
        mean_probs = probs.mean(dim=0)
        aux = self.n_experts * torch.sum(f * mean_probs)

        with torch.no_grad():
            slot_counts = counts.sum(dim=0)
            self.last_stats = {
                "expert_slot_counts": slot_counts.detach().cpu(),
                "n_tokens": int(flat.shape[0]),
                "n_selected": int(flat.shape[0] * self.top_k),
                "active_experts": int((slot_counts > 0).sum().item()),
            }
        return gates, topk_idx, aux


def dispatch_experts(
    x: torch.Tensor,
    gates: torch.Tensor,
    topk_idx: torch.Tensor,
    experts: nn.ModuleList,
) -> torch.Tensor:
    """Compute each expert only for the tokens routed to it (resident weights)."""
    out = torch.zeros_like(x)
    for expert_id, expert in enumerate(experts):
        mask = topk_idx == expert_id
        if not bool(mask.any()):
            continue
        token_idx, slot_idx = mask.nonzero(as_tuple=True)
        y = expert(x[token_idx])
        weight = gates[token_idx, slot_idx].to(y.dtype).unsqueeze(-1)
        out.index_add_(0, token_idx, (y * weight).to(out.dtype))
    return out


def dispatch_experts_streaming(
    x: torch.Tensor,
    gates: torch.Tensor,
    topk_idx: torch.Tensor,
    cache: Any,
    layer_idx: int,
) -> torch.Tensor:
    """Compute each expert for routed tokens only, loading weights from the cache."""
    out = torch.zeros_like(x)
    for expert_id in range(topk_idx.max().item() + 1):
        mask = topk_idx == expert_id
        if not bool(mask.any()):
            continue
        token_idx, slot_idx = mask.nonzero(as_tuple=True)
        weights = cache.get(layer_idx, expert_id)
        y = swiglu_functional(x[token_idx], weights)
        weight = gates[token_idx, slot_idx].to(y.dtype).unsqueeze(-1)
        out.index_add_(0, token_idx, (y * weight).to(out.dtype))
    return out


class MoE(nn.Module):
    """Resident Mixture-of-Experts layer: all expert weights live in the module."""

    def __init__(self, config: LoomConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.router = TopKRouter(config)
        self.experts = nn.ModuleList(
            [SwiGLU(config.d_model, config.expert_d_ff) for _ in range(config.n_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, dim = x.shape
        flat = x.reshape(-1, dim)
        gates, topk_idx, aux = self.router(flat)
        out = dispatch_experts(flat, gates, topk_idx, self.experts)
        return out.reshape(batch, seq_len, dim), aux


class StreamingMoE(nn.Module):
    """Mixture-of-Experts layer whose experts are loaded on demand from an ExpertStore.

    Only the router is resident; selected expert weights are fetched through the
    streaming cache (LRU over RAM/VRAM budget) for each forward pass.
    """

    def __init__(self, config: LoomConfig, layer_idx: int, router: TopKRouter, cache: Any) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.router = router
        self.cache = cache

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, dim = x.shape
        flat = x.reshape(-1, dim)
        gates, topk_idx, aux = self.router(flat)
        out = dispatch_experts_streaming(flat, gates, topk_idx, self.cache, self.layer_idx)
        return out.reshape(batch, seq_len, dim), aux
