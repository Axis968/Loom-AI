"""Configuration objects for LOOM models."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields, replace
from typing import Any


@dataclass
class LoomConfig:
    """Hyper-parameters of a LOOM causal language model.

    The defaults describe the LOOM Micro v0.1 MoE prototype: 8 layers,
    d_model=512, 8 routed SwiGLU experts per layer, top-2 routing.
    See docs/ARCHITECTURE.md for the rationale behind each value.
    """

    # Vocabulary / embedding
    vocab_size: int = 4096
    d_model: int = 512
    max_seq_len: int = 512

    # Transformer body
    n_layers: int = 8
    n_heads: int = 8
    n_kv_heads: int = 8
    d_ff: int = 1024  # dense FFN width (used when a layer is dense)
    dropout: float = 0.0
    norm_eps: float = 1e-5
    rope_theta: float = 10_000.0
    tie_embeddings: bool = True

    # Mixture of Experts
    use_moe: bool = True
    moe_every: int = 1  # 1 = MoE on every layer, 2 = layers 0, 2, 4... (0-indexed)
    n_experts: int = 8
    top_k: int = 2
    expert_d_ff: int = 640
    aux_loss_coef: float = 0.01

    # Initialization
    initializer_range: float = 0.02

    # Special token ids (must match LoomTokenizer)
    pad_token_id: int = 0
    bos_token_id: int = 1
    eos_token_id: int = 2
    unk_token_id: int = 3

    def __post_init__(self) -> None:
        if self.vocab_size < 4:
            raise ValueError("vocab_size must be >= 4 (special tokens)")
        if self.n_layers < 1:
            raise ValueError("n_layers must be >= 1")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if self.use_moe and self.moe_every < 1:
            raise ValueError("moe_every must be >= 1")
        if self.use_moe:
            if not (1 <= self.top_k <= self.n_experts):
                raise ValueError("top_k must satisfy 1 <= top_k <= n_experts")
            if self.n_experts < 1 or self.expert_d_ff < 1:
                raise ValueError("n_experts and expert_d_ff must be >= 1")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError("dropout must be in [0, 1)")
        if not (0 <= self.pad_token_id < self.vocab_size):
            raise ValueError("pad_token_id out of vocabulary")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def kv_dim(self) -> int:
        return self.n_kv_heads * self.head_dim

    def is_moe_layer(self, layer_idx: int) -> bool:
        return bool(self.use_moe) and (layer_idx % self.moe_every == 0)

    @property
    def n_moe_layers(self) -> int:
        if not self.use_moe:
            return 0
        return sum(1 for i in range(self.n_layers) if self.is_moe_layer(i))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LoomConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown LoomConfig fields: {sorted(unknown)}")
        return cls(**data)

    def replace(self, **changes: Any) -> "LoomConfig":
        return replace(self, **changes)
