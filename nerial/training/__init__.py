from dataclasses import asdict
import json
import torch
from torch.nn import functional as F
from ..distributed import sha


def window(path, codec, width):
    ids, seen = [], set()
    for line in path.read_text(encoding="utf8").splitlines():
        r = json.loads(line)
        if r["split"] != "train" or r["id"] in seen or not all(
                isinstance(r[k],str) and r[k].strip() for k in ("text","id","license","source")):
            raise ValueError("invalid train row")
        seen.add(r["id"])
        ids.extend([codec.bos,*codec.encode(r["text"]),codec.eos])
    if len(ids) <= width or min(ids)<0 or max(ids)>=codec.vocab:
        raise ValueError("length or vocabulary")
    return torch.tensor(ids[:width+1]).unsqueeze(0)


def save(path, model, tokenizer, seed, step=0, opt=None, scaler=None):
    if (step == 0) != (opt is None):
        raise ValueError("optimizer required for resume")
    with path.open("xb") as file:
        torch.save(dict(schema=1, config=asdict(model.c), tokenizer=tokenizer,
                        seed=seed, step=step, model=model.state_dict(),
                        optimizer=opt.state_dict() if opt else None,
                        scaler=scaler.state_dict() if scaler is not None else None,
                        rng=torch.get_rng_state()),file)


def restore(path, digest, model, tokenizer, seed, opt=None, scaler=None):
    if sha(path) != digest:
        raise ValueError("checkpoint SHA-256")
    obj = torch.load(path, map_location="cpu", weights_only=True)
    if (obj["schema"],obj["config"],obj["tokenizer"],obj["seed"]) != (1,asdict(model.c),tokenizer,seed):
        raise ValueError("metadata")
    if (opt is None) != (obj["step"] == 0) or (opt is None) != (obj["optimizer"] is None):
        raise ValueError("wrong checkpoint type")
    model.load_state_dict(obj["model"],strict=True)
    if opt is not None:
        opt.load_state_dict(obj["optimizer"])
        if scaler is not None:
            scaler.load_state_dict(obj["scaler"])
    torch.set_rng_state(obj["rng"])
    return obj["step"]


def update(model, batch, opt, scaler, precision):
    device = batch.device.type
    opt.zero_grad(set_to_none=True)
    with torch.autocast(device, dtype=getattr(torch,precision), enabled=precision!="float32"):
        y = model(batch[:,:-1])
        loss = F.cross_entropy(y.float().flatten(0,1),batch[:,1:].reshape(-1))
    if not torch.isfinite(loss):
        raise ArithmeticError("nonfinite loss")
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
    scaler.step(opt)
    scaler.update()
    return loss.item(), norm.item()
