import torch


@torch.inference_mode()
def generate(model, prompt, steps):
    if model.training or steps < 0 or prompt.size(1)+steps > model.c.context:
        raise ValueError("use eval and stay within context")
    past = None
    ids = prompt
    for _ in range(steps):
        logits, past = model(ids, past, cache=True)
        ids = logits[:, -1].argmax(-1, keepdim=True)
        prompt = torch.cat((prompt,ids),1)
    return prompt
