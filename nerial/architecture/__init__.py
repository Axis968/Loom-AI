from dataclasses import dataclass
from pathlib import Path
import json
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Config:
    name: str
    d: int
    l: int
    h: int
    k: int
    f: int
    vocab: int = 260
    context: int = 128
    theta: float = 10000
    tie: bool = True
    checkpoint: bool = False
    attention: str = "sdpa"

    def __post_init__(self):
        dims = (self.d, self.l, self.h, self.k, self.f, self.vocab, self.context)
        if any(type(n) is not int or n < 1 for n in dims):
            raise ValueError("dimensions")
        if self.d % (2*self.h) or self.h % self.k or not 128 <= self.context <= 8192:
            raise ValueError("head geometry or context")
        if self.theta <= 0 or self.attention not in ("sdpa", "math", "native"):
            raise ValueError("theta or attention")

    @classmethod
    def load(cls, name):
        return cls(**json.loads((ROOT / "configs" / (name+".json")).read_text()))

    def count(self):
        d = self.d
        block = 2*d*d + 2*d*d*self.k//self.h + 3*d*self.f + 2*d
        return self.vocab*d*(1 if self.tie else 2) + self.l*block + d


def rope(x, offset):
    cos, sin = offset
    a, b = x.float().chunk(2, dim=-1)
    return torch.cat((a*cos-b*sin, b*cos+a*sin), -1).to(x.dtype)


class Block(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.n1 = nn.RMSNorm(c.d, eps=1e-5)
        self.n2 = nn.RMSNorm(c.d, eps=1e-5)
        self.qkv = nn.Linear(c.d, c.d + 2*c.k*(c.d//c.h), bias=False)
        self.out = nn.Linear(c.d, c.d, bias=False)
        self.up = nn.Linear(c.d, 2*c.f, bias=False)
        self.down = nn.Linear(c.f, c.d, bias=False)

    def forward(self, x, rot, mask, past=None):
        c = self.c
        b, t, d = x.shape
        z = self.qkv(self.n1(x)).view(b,t,c.h+2*c.k,d//c.h).transpose(1,2)
        q,k,v = z.split((c.h,c.k,c.k), 1)
        q,k = rope(q,rot), rope(k,rot)
        if past is not None:
            k,v = [torch.cat(pair, 2) for pair in zip(past,(k,v))]
        state = (k,v)
        if c.attention != "native":
            k,v = [a.repeat_interleave(c.h//c.k, 1) for a in state]
        if c.attention == "math":
            scores = q.float() @ k.float().transpose(-2,-1) / (d//c.h)**0.5
            allowed = mask if mask is not None else torch.ones(t,t,device=x.device,dtype=torch.bool).tril()
            y = scores.masked_fill(~allowed, -torch.inf).softmax(-1).to(v.dtype) @ v
        else:
            y = F.scaled_dot_product_attention(q,k,v,attn_mask=mask,
                    is_causal=mask is None, enable_gqa=c.attention=="native")
        x = x + self.out(y.transpose(1,2).reshape(b,t,d))
        gate, value = self.up(self.n2(x)).chunk(2,-1)
        return x + self.down(F.silu(gate)*value), state


class LM(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.c = c
        self.embed = nn.Embedding(c.vocab,c.d)
        self.layers = nn.ModuleList(Block(c) for _ in range(c.l))
        self.norm = nn.RMSNorm(c.d,eps=1e-5)
        self.head = nn.Linear(c.d,c.vocab,bias=False)
        if c.tie:
            self.head.weight = self.embed.weight
        nn.init.normal_(self.embed.weight,std=0.02)

    def rotation(self, pos):
        n = self.c.d//self.c.h
        freq = self.c.theta ** (-torch.arange(0,n,2,device=pos.device).float()/n)
        angle = pos[:,None].float()*freq
        return angle.cos(), angle.sin()

    def forward(self, ids, past=None, cache=False):
        if past is not None and (not cache or len(past)!=self.c.l):
            raise ValueError("cache mismatch")
        if cache and self.training:
            raise ValueError("eval only")
        start = 0 if past is None else past[0][0].size(2)
        end = start + ids.size(1)
        if end > self.c.context or end == start:
            raise ValueError("context")
        pos = torch.arange(start,end,device=ids.device)
        mask = None if not start else torch.arange(end,device=ids.device) <= pos[:,None]
        rot = self.rotation(pos)
        x = self.embed(ids)
        states = []
        for i, block in enumerate(self.layers):
            if self.training and self.c.checkpoint:
                x = checkpoint(lambda z, layer=block: layer(z,rot,mask)[0], x, use_reentrant=False)
            else:
                x, state = block(x,rot,mask,None if past is None else past[i])
                if cache:
                    states.append(state)
        logits = self.head(self.norm(x))
        return (logits,states) if cache else logits
