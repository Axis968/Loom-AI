from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from conftest import SAMPLE_FR, tiny_config
from loom.checkpoint import load_checkpoint
from loom.generate import generate, generate_text
from loom.model import LoomForCausalLM
from loom.training.data import TokenDataset
from loom.training.trainer import Trainer, TrainConfig


def _write_tokens(tokenizer, path: Path, repeats: int = 8) -> int:
    text = (SAMPLE_FR + "\n") * repeats
    ids = tokenizer.encode(text) + [tokenizer.eos_token_id]
    arr = np.asarray(ids, dtype=np.uint16)
    arr.tofile(path)
    return int(arr.size)


def test_train_tiny_model_and_generate_from_own_weights(tokenizer, tmp_path):
    tokens_path = tmp_path / "tokens.bin"
    token_count = _write_tokens(tokenizer, tokens_path, repeats=10)
    assert token_count > 500
    config = tiny_config(vocab_size=tokenizer.vocab_size, max_seq_len=64)
    torch.manual_seed(123)
    model = LoomForCausalLM(config)
    dataset = TokenDataset(tokens_path, seq_len=32, val_fraction=0.1, min_val_tokens=64)
    run_dir = tmp_path / "run"
    train_config = TrainConfig(
        total_steps=60,
        batch_size=4,
        seq_len=32,
        grad_accum=1,
        lr=3e-3,
        min_lr_ratio=0.1,
        warmup_steps=6,
        weight_decay=0.01,
        grad_clip=1.0,
        log_interval=1000,
        eval_interval=30,
        eval_batches=2,
        save_interval=30,
        seed=1337,
        device="cpu",
        amp=False,
        out_dir=str(run_dir),
    )
    trainer = Trainer(model, dataset, train_config)
    initial = trainer.evaluate()
    summary = trainer.train()
    final = summary["final_eval"]
    assert final["val_loss"] < initial["val_loss"] - 0.5
    assert final["val_ppl"] > 0

    ckpt_path = Path(summary["latest_checkpoint"])
    assert ckpt_path.is_file()
    assert (run_dir / "checkpoints" / "final.pt").is_file()
    assert (run_dir / "checkpoints" / "step_000030.pt").is_file()
    assert (run_dir / "checkpoints" / "step_000060.pt").is_file()
    checkpoint = load_checkpoint(ckpt_path)
    assert checkpoint["step"] == 60
    assert checkpoint["extra"]["model_config"]["vocab_size"] == tokenizer.vocab_size
    assert checkpoint["optimizer_state"] is not None

    log_lines = [
        json.loads(line)
        for line in (run_dir / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()
    ]
    assert any(r.get("event") == "step" and "val_loss" in r for r in log_lines)
    summary_file = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary_file["final_step"] == 60
    assert summary_file["total_params"] > summary_file["active_params"]

    # The rebuilt model generates text using only its own trained weights.
    rebuilt = LoomForCausalLM(config)
    rebuilt.load_state_dict(checkpoint["model_state"])
    rebuilt.eval()
    prompt = "Le petit chat"
    prompt_ids = [config.bos_token_id] + tokenizer.encode(prompt)
    generated_ids = generate(
        rebuilt, prompt_ids, max_new_tokens=24, temperature=0.0, seed=0
    )
    assert len(generated_ids) > len(prompt_ids)
    decoded = tokenizer.decode(generated_ids)
    assert decoded.startswith(prompt)

    text = generate_text(
        rebuilt, tokenizer, prompt=prompt, max_new_tokens=12, temperature=0.0
    )
    assert text.startswith(prompt)

    # Sampling is reproducible with a fixed seed.
    first = generate(rebuilt, [config.bos_token_id], max_new_tokens=12, temperature=0.9, seed=42)
    second = generate(rebuilt, [config.bos_token_id], max_new_tokens=12, temperature=0.9, seed=42)
    assert first == second

    # A freshly initialised model produces different output: generation depends on weights.
    torch.manual_seed(999)
    untrained = LoomForCausalLM(config).eval()
    fresh_ids = generate(untrained, prompt_ids, max_new_tokens=24, temperature=0.0, seed=0)
    assert fresh_ids != generated_ids


def test_checkpoint_resume_matches_uninterrupted_training(tokenizer, tmp_path):
    tokens_path = tmp_path / "tokens.bin"
    _write_tokens(tokenizer, tokens_path, repeats=6)
    config = tiny_config(vocab_size=tokenizer.vocab_size, max_seq_len=64)
    dataset = TokenDataset(tokens_path, seq_len=16, val_fraction=0.1, min_val_tokens=32)

    common = dict(
        batch_size=2,
        seq_len=16,
        lr=1e-3,
        warmup_steps=2,
        weight_decay=0.01,
        log_interval=0,
        eval_interval=0,
        eval_batches=1,
        save_interval=4,
        seed=42,
        device="cpu",
        amp=False,
    )

    def fresh_model() -> LoomForCausalLM:
        torch.manual_seed(42)
        return LoomForCausalLM(config)

    resumed_dir = tmp_path / "resumed"
    full_dir = tmp_path / "full"

    model_a = fresh_model()
    Trainer(
        model_a,
        dataset,
        TrainConfig(
            total_steps=8, max_steps=4, out_dir=str(resumed_dir), **common
        ),
    ).train()
    resume_path = resumed_dir / "checkpoints" / "latest.pt"
    assert load_checkpoint(resume_path)["step"] == 4
    summary_a = Trainer(
        model_a,
        dataset,
        TrainConfig(
            total_steps=8, out_dir=str(resumed_dir), resume=str(resume_path), **common
        ),
    ).train()

    model_b = fresh_model()
    summary_b = Trainer(
        model_b, dataset, TrainConfig(total_steps=8, out_dir=str(full_dir), **common)
    ).train()

    assert summary_a["final_step"] == summary_b["final_step"] == 8
    assert abs(summary_a["last_train_loss"] - summary_b["last_train_loss"]) < 1e-5
    state_a = model_a.state_dict()
    state_b = model_b.state_dict()
    assert set(state_a) == set(state_b)
    for key in state_a:
        assert torch.allclose(state_a[key], state_b[key], atol=1e-6, rtol=1e-4), key
