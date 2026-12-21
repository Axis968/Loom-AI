from __future__ import annotations

import pytest
import torch

from conftest import tiny_config
from loom.generate import generate
from loom.memory import ExpertCache, select_device
from loom.model import LoomForCausalLM, load_streaming_model
from loom.streaming import ExpertStore

cuda_required = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA device not available"
)


@cuda_required
def test_cuda_forward_backward_and_greedy_parity():
    config = tiny_config()
    torch.manual_seed(7)
    cpu_model = LoomForCausalLM(config).eval()
    cuda_model = LoomForCausalLM(config)
    cuda_model.load_state_dict(cpu_model.state_dict())
    cuda_model.to("cuda").eval()

    torch.manual_seed(8)
    ids = torch.randint(0, config.vocab_size, (2, 12))
    targets = torch.randint(0, config.vocab_size, (2, 12))
    with torch.no_grad():
        cpu_out = cpu_model(ids, targets)
        cuda_out = cuda_model(ids.to("cuda"), targets.to("cuda"))
    assert cuda_out.logits.device.type == "cuda"
    assert torch.allclose(cuda_out.logits.cpu(), cpu_out.logits, atol=1e-4, rtol=1e-4)
    assert abs(float(cuda_out.loss.cpu()) - float(cpu_out.loss)) < 1e-4

    # Backward on CUDA reaches router and experts.
    cuda_model.train()
    cuda_model.zero_grad(set_to_none=True)
    out = cuda_model(ids.to("cuda"), targets.to("cuda"))
    out.loss.backward()
    for layer_idx, moe in cuda_model.moe_modules():
        assert moe.router.weight.grad is not None
        assert torch.isfinite(moe.router.weight.grad).all()
        assert any(e.down_proj.weight.grad is not None for e in moe.experts)

    # Greedy generation on CUDA matches CPU for the same weights.
    cuda_model.eval()
    prompt = [config.bos_token_id, 5, 9]
    cpu_ids = generate(cpu_model, prompt, max_new_tokens=8, temperature=0.0)
    cuda_ids = generate(cuda_model, prompt, max_new_tokens=8, temperature=0.0, device="cuda")
    assert cpu_ids == cuda_ids


@cuda_required
def test_cuda_autocast_bf16_training_step_is_finite():
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("bfloat16 autocast requires Ampere or newer")
    config = tiny_config()
    torch.manual_seed(9)
    model = LoomForCausalLM(config).to("cuda")
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    ids = torch.randint(0, config.vocab_size, (2, 16), device="cuda")
    targets = torch.randint(0, config.vocab_size, (2, 16), device="cuda")
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        out = model(ids, targets)
        loss = out.loss
    assert torch.isfinite(loss)
    loss.backward()
    assert all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    optimizer.step()


@cuda_required
def test_cuda_streaming_store_parity_and_vram_budget(tmp_path):
    config = tiny_config()
    torch.manual_seed(10)
    resident = LoomForCausalLM(config).eval()
    store = ExpertStore.save_from_model(resident, tmp_path / "store")

    device = select_device("cuda")
    assert device.type == "cuda"
    cache = ExpertCache(store, device=device, dtype=torch.float32)
    assert cache.capacity >= 1
    assert cache.capacity <= store.total_experts()
    streaming = load_streaming_model(store, cache, device=device)

    torch.manual_seed(11)
    ids = torch.randint(0, config.vocab_size, (2, 10))
    with torch.no_grad():
        ref = resident(ids)
        got = streaming(ids.to(device))
    assert torch.allclose(got.logits.cpu(), ref.logits, atol=1e-4, rtol=1e-4)
    stats = cache.stats()
    assert stats["loads"] > 0 and stats["capacity"] >= 1
