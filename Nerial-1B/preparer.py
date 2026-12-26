"""Calibrage français, réduction structurée et adaptation supervisée de Nérial."""
import argparse
import hashlib
import json
import random

import torch
from torch import nn
from torch.nn import functional as F
from architecture import ROOT, load, tokenizer, save_file, SOURCE_SHA
from dialogue import encode, prefix

WIDTH = 6464
DATA = ROOT / "dialogues.json"
TRAIN_SYSTEM = ("Tu es Nérial, un assistant local. Réponds en français, de façon naturelle, "
                "claire et concise. Respecte les consignes. Si une information manque, demande une précision.")


def examples(tok):
    for turns in json.loads(DATA.read_text("utf-8")):
        history = []
        ids, targets = [], []
        for q, a in zip(turns[::2], turns[1::2]):
            prompt = prefix(tok, history, q, system=TRAIN_SYSTEM)
            answer = encode(tok, a) + [7]
            ids = prompt + answer
            targets += list(range(len(prompt)-1, len(ids)-1))
            history.append((q, a))
        yield ids, targets


def batch(rows, device):
    length = 32*((max(len(ids) for ids, _ in rows)+31)//32)
    inputs, batches, positions, labels = [], [], [], []
    for i, (ids, selected) in enumerate(rows):
        inputs.append(ids + [0]*(length-len(ids)))
        batches += [i]*len(selected)
        positions += selected
        labels += [ids[j+1] for j in selected]
    x, b, pos, y = [torch.tensor(t, device=device) for t in (inputs, batches, positions, labels)]
    return x, (b, pos), y


@torch.no_grad()
def reduce_width(model, rows):
    # Importance d'un neurone = énergie de son activation × norme au carré
    # de la colonne correspondante de la projection descendante.
    device = model.embed.weight.device
    energies, handles = {}, []
    def observe(layer, args):
        energy = args[0].float().square().sum((0, 1))
        energies[layer] = energies.get(layer, 0) + energy

    for layer in model.layers:
        handles.append(layer.down.register_forward_pre_hook(observe))
    for ids, _ in rows:
        model(torch.tensor([ids], device=device), cache=True)
    for handle in handles:
        handle.remove()
    for layer in model.layers:
        down, up = layer.down, layer.up
        scores = energies[down] * down.weight.float().square().sum(0)
        kept = scores.topk(WIDTH).indices.sort().values
        gate, value = up.weight.chunk(2)
        up.weight = nn.Parameter(torch.cat([gate[kept], value[kept]]), requires_grad=False)
        down.weight = nn.Parameter(down.weight[:, kept].contiguous(), requires_grad=False)
        up.out_features = 2*WIDTH
        down.in_features = WIDTH


class LoRA(nn.Module):
    def __init__(self, base, rank=8):
        super().__init__()
        self.base = base
        self.a = nn.Parameter(torch.randn(rank, base.in_features, device=base.weight.device)*0.01)
        self.b = nn.Parameter(torch.zeros(base.out_features, rank, device=base.weight.device))

    def forward(self, x):
        change = F.linear(F.linear(x.float(), self.a), self.b)
        return self.base(x) + change.to(x.dtype)

    @torch.no_grad()
    def merge(self):
        w = self.base.weight
        w.copy_(w.float() + self.b @ self.a)
        return self.base


def adapt(model, rows, epochs):
    device = model.embed.weight.device
    layers = model.layers[-8:]
    for layer in layers:
        layer.down = LoRA(layer.down)
        layer.out = LoRA(layer.out)
    params = [p for p in model.parameters() if p.requires_grad]
    print("Paramètres LoRA", sum(p.numel() for p in params))
    optim = torch.optim.AdamW(params, lr=0.00038)
    for epoch in range(epochs):
        random.shuffle(rows)
        total, count = 0., 0
        for start in range(0, len(rows), 4):
            x, select, labels = batch(rows[start:start+4], device)
            optim.zero_grad(set_to_none=True)
            logits = model(x, select=select)
            loss = F.cross_entropy(logits.float(), labels)
            if not torch.isfinite(loss):
                raise ValueError("Perte non finie")
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.)
            optim.step()
            total += loss.item()*len(labels)
            count += len(labels)
        print(f"Époque {epoch+1} | perte sur les réponses {total/count:.4f} | {count} jetons")
    for layer in layers:
        layer.down = layer.down.merge()
        layer.out = layer.out.merge()


def build(full, epochs):
    random.seed(42)
    torch.manual_seed(42)
    model = load()
    rows = list(examples(tokenizer()))
    if not full:
        print("Calibrage du réseau")
        reduce_width(model, rows)
    if epochs:
        adapt(model, rows, epochs)
    count = sum(p.numel() for p in model.parameters())
    dest = ROOT / "poids" / ("nerial-large.safetensors" if full else "nerial-1b.safetensors")
    out = dest.with_suffix(".tmp")
    save_file({k: v.cpu().contiguous() for k, v in model.state_dict().items()}, str(out),
              metadata={"source_sha256": SOURCE_SHA, "changes": f"Nerial FR, reduced={not full}, LoRA epochs={epochs}",
                        "parameters": str(count), "corpus_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest()})
    with out.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    out.replace(dest)
    dest.with_suffix(".sha256").write_text(digest + "\n", "ascii")
    print(dest, count, digest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true")
    parser.add_argument("--epochs", type=int, default=2)
    args = parser.parse_args()
    build(args.large, args.epochs)
