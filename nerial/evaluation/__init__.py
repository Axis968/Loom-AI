import torch
from ..inference import generate


@torch.inference_mode()
def check(model, ids):
    model.eval()
    full = model(ids)
    _, state = model(ids[:,:-2],cache=True)
    cached, _ = model(ids[:,-2:],state,cache=True)
    torch.testing.assert_close(full[:,-2:],cached,atol=2e-4,rtol=2e-4)
    output = generate(model,ids,8)
    return dict(schema=1, task="cache-greedy", split="smoke",
                max_error=(full[:,-2:]-cached).abs().max().item(),
                generated=output[0,-8:].tolist())
