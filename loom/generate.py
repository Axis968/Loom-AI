"""Autoregressive sampling from a LOOM model (no external runtime or API)."""

from __future__ import annotations

from typing import Sequence

import torch

from .model.model import LoomForCausalLM


def _sample_probs(logits: torch.Tensor, top_k: int, top_p: float) -> torch.Tensor:
    if top_k and top_k > 0:
        k = min(int(top_k), logits.numel())
        kth_value = torch.topk(logits, k).values[-1]
        logits = logits.masked_fill(logits < kth_value, float("-inf"))
    probs = torch.softmax(logits, dim=-1)
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        keep = (cumulative - sorted_probs) < top_p
        keep[0] = True
        filtered = torch.zeros_like(probs).scatter(0, sorted_idx, sorted_probs * keep)
        total = filtered.sum()
        if torch.isfinite(total) and total > 0:
            probs = filtered / total
    return probs


@torch.no_grad()
def generate(
    model: LoomForCausalLM,
    prompt_ids: Sequence[int],
    max_new_tokens: int = 64,
    temperature: float = 0.8,
    top_k: int = 40,
    top_p: float = 0.9,
    seed: int | None = None,
    eos_token_id: int | None = None,
    repetition_penalty: float = 1.0,
    device: str | torch.device | None = None,
) -> list[int]:
    """Generate token ids from ``model`` using only its own weights.

    Sampling is performed on CPU with a dedicated generator for reproducibility,
    so results are identical across devices for a given seed and model weights.
    """
    model.eval()
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:  # pragma: no cover - parameterless toy model
            device = torch.device("cpu")
    device = torch.device(device)
    if not prompt_ids:
        raise ValueError("prompt_ids must contain at least one token id")
    eos = model.config.eos_token_id if eos_token_id is None else eos_token_id
    ids = torch.tensor([list(map(int, prompt_ids))], dtype=torch.long, device=device)
    generator = torch.Generator(device="cpu")
    if seed is not None:
        generator.manual_seed(int(seed))
    max_ctx = model.config.max_seq_len

    for _ in range(max_new_tokens):
        context = ids[:, -max_ctx:]
        logits = model(context).logits[0, -1, :].detach().float().cpu()
        if repetition_penalty and repetition_penalty != 1.0:
            for token in set(ids[0].tolist()):
                if 0 <= token < logits.numel():
                    logits[token] = (
                        logits[token] / repetition_penalty
                        if logits[token] > 0
                        else logits[token] * repetition_penalty
                    )
        if temperature is None or temperature <= 0:
            next_id = int(torch.argmax(logits).item())
        else:
            scaled = logits / float(temperature)
            if (top_k and top_k > 0) or (top_p is not None and top_p < 1.0):
                probs = _sample_probs(scaled, top_k, top_p)
            else:
                probs = torch.softmax(scaled, dim=-1)
            if not torch.isfinite(probs).all() or float(probs.sum()) <= 0.0:
                probs = torch.softmax(scaled, dim=-1)
            next_id = int(torch.multinomial(probs, 1, generator=generator).item())
        ids = torch.cat(
            [ids, torch.tensor([[next_id]], dtype=torch.long, device=device)], dim=1
        )
        if eos is not None and next_id == eos:
            break
    return ids[0].tolist()


def generate_text(
    model: LoomForCausalLM,
    tokenizer,
    prompt: str = "",
    **kwargs,
) -> str:
    """Encode a prompt, generate continuations and decode the full sequence."""
    ids = tokenizer.encode(prompt) if prompt else []
    bos = model.config.bos_token_id
    if not ids or ids[0] != bos:
        ids = [bos] + ids
    output_ids = generate(model, ids, **kwargs)
    return tokenizer.decode(output_ids)
