"""Nérial 1B. Adaptation de natif/architecture.py (Loom AI, MIT).
Blocs hybrides compatibles LFM2.5, cache causal et projection sélective.
"""
from pathlib import Path
import hashlib
import sys
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / ".deps"))
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer

BASE = ROOT / "poids" / "model.safetensors"
CODEC = ROOT / "poids" / "tokenizer.json"
SOURCE_SHA = "1ba63d9adb03ae43581db0e136e4416febe0441aff7296397bd455fb6017f73a"
CODEC_SHA = "df1d8d5ec5d091b460562ffd545e4a5e91d17d4a0db7ebe733be34ed374377bd"
ATTENTION = (2, 5, 8, 10, 12, 14)
D, H, K, V = 2048, 32, 8, 65536
CONTEXT = 4096


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"Empreinte SHA-256 incorrecte pour {path.name}")


def tokenizer():
    verify(CODEC, CODEC_SHA)
    tok = Tokenizer.from_file(str(CODEC))
    # Les délimiteurs sont ajoutés par ID. Le texte saisi reste littéral.
    tok.encode_special_tokens = True
    return tok


def rope(x, rot):
    cos, sin = rot
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a*cos-b*sin, b*cos+a*sin), -1).to(x.dtype)


class Block(nn.Module):
    def __init__(self, attention, width):
        super().__init__()
        self.attention = attention
        self.n1 = nn.RMSNorm(D, eps=1e-5)
        self.n2 = nn.RMSNorm(D, eps=1e-5)
        if attention:
            self.qkv = nn.Linear(D, D+2*K*(D//H), bias=False)
            self.qnorm = nn.RMSNorm(D//H, eps=1e-5)
            self.knorm = nn.RMSNorm(D//H, eps=1e-5)
        else:
            self.proj = nn.Linear(D, 3*D, bias=False)
            self.kernel = nn.Parameter(torch.empty(3, D))
        self.out = nn.Linear(D, D, bias=False)
        self.up = nn.Linear(D, 2*width, bias=False)
        self.down = nn.Linear(width, D, bias=False)

    def mix(self, x, rot, mask, past):
        b, t, d = x.shape
        if not self.attention:
            left, right, value = self.proj(x).chunk(3, dim=-1)
            history = x.new_zeros(b, 2, d) if past is None else past
            z = torch.cat((history, left * value), dim=1)
            y = z[:, :-2]*self.kernel[0] + z[:, 1:-1]*self.kernel[1] + z[:, 2:]*self.kernel[2]
            return right * y, z[:, -2:].clone()

        z = self.qkv(x).view(b, t, H+2*K, d//H).transpose(1, 2)
        q, k, v = z.split((H, K, K), 1)
        q, k = rope(self.qnorm(q), rot), rope(self.knorm(k), rot)
        if past is not None:
            k, v = [torch.cat(pair, 2) for pair in zip(past, (k, v))]
        state = (k, v)
        k, v = [a.repeat_interleave(H//K, 1) for a in state]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=past is None)
        return y.transpose(1, 2).reshape(b, t, d), state

    def forward(self, x, rot, mask, past=None):
        y, state = self.mix(self.n1(x), rot, mask, past)
        x = x + self.out(y)
        gate, value = self.up(self.n2(x)).chunk(2, -1)
        return x + self.down(F.silu(gate)*value), state


class LM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        self.layers = nn.ModuleList(Block(i in ATTENTION, width) for i in range(16))
        self.norm = nn.RMSNorm(D, eps=1e-5)

    def rotation(self, pos):
        n = D//H
        freq = 1e6 ** (-torch.arange(0, n, 2, device=pos.device).float()/n)
        angle = pos[:, None].float()*freq
        return angle.cos(), angle.sin()

    def forward(self, ids, past=None, cache=False, select=None):
        if past is not None and (not cache or len(past) != len(self.layers)):
            raise ValueError("Cache invalide")
        start = 0 if past is None else past[ATTENTION[0]][0].size(2)
        end = start + ids.size(1)
        if end > CONTEXT or end == start:
            raise ValueError("Contexte invalide")
        pos = torch.arange(start, end, device=ids.device)
        mask = None
        if start and ids.size(1) > 1:
            mask = torch.arange(end, device=ids.device) <= pos[:, None]
        rot = self.rotation(pos)
        x = self.embed(ids)
        states = []
        for i, block in enumerate(self.layers):
            x, state = block(x, rot, mask, None if past is None else past[i])
            if cache:
                states.append(state)
        if select is not None:
            x = x[select]
        elif cache:
            x = x[:, -1]
        logits = F.linear(self.norm(x), self.embed.weight)
        return (logits, states) if cache else logits


def convert(state):
    def take(name):
        return state.pop("model." + name + ".weight")

    result = {"embed.weight": take("embed_tokens"), "norm.weight": take("embedding_norm")}
    for i in range(16):
        def get(name):
            return take(f"layers.{i}." + name)

        block = {
            "n1.weight": get("operator_norm"),
            "n2.weight": get("ffn_norm"),
            "up.weight": torch.cat([get("feed_forward.w1"), get("feed_forward.w3")]),
            "down.weight": get("feed_forward.w2"),
        }
        if i in ATTENTION:
            block["qkv.weight"] = torch.cat([get(f"self_attn.{j}_proj") for j in "qkv"])
            block["qnorm.weight"] = get("self_attn.q_layernorm")
            block["knorm.weight"] = get("self_attn.k_layernorm")
            block["out.weight"] = get("self_attn.out_proj")
        else:
            block["proj.weight"] = get("conv.in_proj")
            block["kernel"] = get("conv.conv")[:, 0].T.contiguous()
            block["out.weight"] = get("conv.out_proj")
        result.update({f"layers.{i}.{name}": tensor for name, tensor in block.items()})
    if state:
        raise ValueError("Poids inattendus")
    return result


def load(path=BASE, sha=SOURCE_SHA, device="auto"):
    torch.set_num_threads(6)
    if device == "auto":
        device = "xpu" if torch.xpu.is_available() else "cpu"
    verify(path, sha)
    weights = load_file(str(path))
    if path == BASE:
        weights = convert(weights)
    width = weights["layers.0.down.weight"].shape[1]
    with torch.device("meta"):
        model = LM(width)
    model.load_state_dict(weights, strict=True, assign=True)
    model.eval().requires_grad_(False)
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    return model.to(device=device, dtype=dtype)
