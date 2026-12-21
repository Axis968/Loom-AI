"""LOOM causal language model (Transformer + Mixture-of-Experts)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F
from torch import nn

from ..config import LoomConfig
from .layers import CausalSelfAttention, RMSNorm, SwiGLU
from .moe import MoE, StreamingMoE, TopKRouter


@dataclass
class LoomOutput:
    logits: torch.Tensor
    loss: torch.Tensor | None = None
    ce_loss: torch.Tensor | None = None
    aux_loss: torch.Tensor | None = None


class LoomBlock(nn.Module):
    """Pre-norm Transformer block with attention + dense or MoE FFN."""

    def __init__(self, config: LoomConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = CausalSelfAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.is_moe = config.is_moe_layer(layer_idx)
        self.ffn: nn.Module = (
            MoE(config, layer_idx) if self.is_moe else SwiGLU(config.d_model, config.d_ff)
        )
        self.resid_dropout: nn.Module = (
            nn.Dropout(config.dropout) if config.dropout > 0 else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
        x = x + self.resid_dropout(self.attn(self.attn_norm(x)))
        h = self.ffn_norm(x)
        if isinstance(self.ffn, (MoE, StreamingMoE)):
            ffn_out, aux = self.ffn(h)
            return x + self.resid_dropout(ffn_out), aux
        return x + self.resid_dropout(self.ffn(h)), None


class LoomForCausalLM(nn.Module):
    """Decoding-only Transformer language model with optional MoE layers."""

    def __init__(self, config: LoomConfig) -> None:
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            [LoomBlock(config, layer_idx) for layer_idx in range(config.n_layers)]
        )
        self.final_norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self._streaming = False

        self.apply(self._init_weights)
        residual_std = config.initializer_range / math.sqrt(2 * config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.o_proj.weight, mean=0.0, std=residual_std)
            if isinstance(block.ffn, MoE):
                for expert in block.ffn.experts:
                    nn.init.normal_(expert.down_proj.weight, mean=0.0, std=residual_std)
            elif isinstance(block.ffn, SwiGLU):
                nn.init.normal_(block.ffn.down_proj.weight, mean=0.0, std=residual_std)

        if config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, RMSNorm):
            nn.init.ones_(module.weight)
        elif isinstance(module, TopKRouter):
            nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)

    def forward(
        self, input_ids: torch.Tensor, targets: torch.Tensor | None = None
    ) -> LoomOutput:
        batch, seq_len = input_ids.shape
        if seq_len > self.config.max_seq_len:
            raise ValueError(
                f"Sequence length {seq_len} exceeds max_seq_len={self.config.max_seq_len}"
            )
        x = self.tok_embeddings(input_ids)
        auxes: list[torch.Tensor] = []
        for block in self.blocks:
            x, aux = block(x)
            if aux is not None:
                auxes.append(aux)
        x = self.final_norm(x)
        logits = self.lm_head(x)

        aux_loss: torch.Tensor | None = None
        ce_loss: torch.Tensor | None = None
        loss: torch.Tensor | None = None
        if auxes:
            aux_loss = torch.stack(auxes).mean() * self.config.aux_loss_coef
        if targets is not None:
            ce_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                targets.reshape(-1).long(),
                ignore_index=-100,
            )
            loss = ce_loss if aux_loss is None else ce_loss + aux_loss
        return LoomOutput(logits=logits, loss=loss, ce_loss=ce_loss, aux_loss=aux_loss)

    def moe_modules(self) -> list[tuple[int, MoE | StreamingMoE]]:
        return [
            (i, block.ffn)
            for i, block in enumerate(self.blocks)
            if isinstance(block.ffn, (MoE, StreamingMoE))
        ]

    def router_stats(self) -> dict[int, dict | None]:
        return {
            i: block.ffn.router.last_stats
            for i, block in enumerate(self.blocks)
            if isinstance(block.ffn, (MoE, StreamingMoE))
        }

    def enable_streaming(self, cache) -> "LoomForCausalLM":
        """Replace resident MoE experts with streamed experts backed by ``cache``."""
        for layer_idx, block in enumerate(self.blocks):
            if isinstance(block.ffn, MoE):
                block.ffn = StreamingMoE(self.config, layer_idx, block.ffn.router, cache)
        self._streaming = True
        return self


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        p.numel() for p in model.parameters() if p.requires_grad or not trainable_only
    )


def count_parameters_by_kind(model: LoomForCausalLM) -> dict[str, int]:
    """Break parameter counts down into embedding / attention / router / experts."""
    counts = {"embedding": 0, "attention": 0, "norms": 0, "router": 0, "dense_ffn": 0, "experts": 0}
    tied_lm_head = model.config.tie_embeddings and model.lm_head.weight is model.tok_embeddings.weight
    for name, param in model.named_parameters():
        n = param.numel()
        if name == "lm_head.weight" and tied_lm_head:
            continue
        if "tok_embeddings" in name or name == "lm_head.weight":
            counts["embedding"] += n
        elif "router" in name:
            counts["router"] += n
        elif "experts" in name:
            counts["experts"] += n
        elif "attn" in name:
            counts["attention"] += n
        elif "norm" in name:
            counts["norms"] += n
        elif "ffn" in name:
            counts["dense_ffn"] += n
        else:
            counts["norms"] += n
    return counts


def estimate_active_parameters(config: LoomConfig, top_k: int | None = None) -> int:
    """Analytical count of parameters touched per token in a MoE forward pass.

    Conventions: a tied embedding/LM head table is counted once; a non-tied
    LM head is counted separately; only ``top_k`` experts per MoE layer are
    counted as active. This is the metric used for dense-vs-adaptive comparison.
    """
    k = config.top_k if top_k is None else top_k
    total = config.vocab_size * config.d_model + config.d_model  # token embedding + final norm
    if not config.tie_embeddings:
        total += config.vocab_size * config.d_model
    attention = (
        config.d_model * config.n_heads * config.head_dim
        + 2 * config.d_model * config.kv_dim
        + config.n_heads * config.head_dim * config.d_model
    )
    for layer_idx in range(config.n_layers):
        total += 2 * config.d_model + attention  # norms + attention
        if config.is_moe_layer(layer_idx):
            total += config.n_experts * config.d_model  # router matrix
            total += k * 3 * config.d_model * config.expert_d_ff
        else:
            total += 3 * config.d_model * config.d_ff
    return total


def load_streaming_model(store, cache, dtype: torch.dtype | None = None, device=None) -> LoomForCausalLM:
    """Rebuild a model from an ExpertStore and attach streamed experts.

    Shared weights (embeddings, attention, norms, routers) are loaded from the
    store's shared file; expert weights stay on disk and are fetched through
    ``cache`` on demand.
    """
    config = LoomConfig.from_dict(store.manifest["config"])
    model = LoomForCausalLM(config)
    shared = store.load_shared(dtype=dtype or torch.float32)
    if config.tie_embeddings and "lm_head.weight" not in shared and "tok_embeddings.weight" in shared:
        shared["lm_head.weight"] = shared["tok_embeddings.weight"]
    missing, unexpected = model.load_state_dict(shared, strict=False)
    non_expert_missing = [key for key in missing if ".ffn.experts." not in key]
    if non_expert_missing or unexpected:
        raise RuntimeError(
            "Shared weight mismatch while loading streaming model: "
            f"missing={non_expert_missing}, unexpected={list(unexpected)}"
        )
    if device is not None:
        model.to(device)
    model.enable_streaming(cache)
    model.eval()
    return model
