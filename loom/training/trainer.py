"""Training loop with deterministic batching, evaluation and resumable checkpoints."""

from __future__ import annotations

import contextlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..checkpoint import load_checkpoint, save_checkpoint
from ..memory import select_device
from ..model.model import LoomForCausalLM, count_parameters, estimate_active_parameters
from .data import TokenDataset, make_generator


@dataclass
class TrainConfig:
    total_steps: int = 100
    max_steps: int | None = None  # optional early stop; LR schedule still uses total_steps
    batch_size: int = 8
    seq_len: int = 128
    grad_accum: int = 1
    lr: float = 3e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 10
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0
    log_interval: int = 10
    eval_interval: int = 50
    eval_batches: int = 4
    save_interval: int = 100
    keep_step_checkpoints: bool = True
    seed: int = 1337
    device: str = "auto"
    amp: bool = True
    out_dir: str = "runs/experiment"
    resume: str | None = None

    def __post_init__(self) -> None:
        if self.total_steps < 0:
            raise ValueError("total_steps must be >= 0")
        if self.max_steps is not None and self.max_steps < 0:
            raise ValueError("max_steps must be >= 0 or None")
        if self.batch_size < 1 or self.seq_len < 1 or self.grad_accum < 1:
            raise ValueError("batch_size, seq_len and grad_accum must be >= 1")
        if self.eval_batches < 1:
            raise ValueError("eval_batches must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TrainConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def lr_at(step: int, config: TrainConfig) -> float:
    """Linear warmup followed by cosine decay to ``lr * min_lr_ratio``."""
    warmup = max(0, int(config.warmup_steps))
    if config.total_steps <= 0:
        return config.lr
    if warmup > 0 and step < warmup:
        return config.lr * float(step + 1) / float(warmup)
    decay_steps = max(1, config.total_steps - warmup)
    progress = min(1.0, max(0.0, (step - warmup) / decay_steps))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return config.lr * (config.min_lr_ratio + (1.0 - config.min_lr_ratio) * cosine)


def build_optimizer(model: torch.nn.Module, config: TrainConfig) -> torch.optim.AdamW:
    decay: list[torch.nn.Parameter] = []
    no_decay: list[torch.nn.Parameter] = []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (decay if param.dim() >= 2 else no_decay).append(param)
    groups = [
        {"params": decay, "weight_decay": config.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=config.lr, betas=(config.beta1, config.beta2))


class Trainer:
    """Minimal, explicit and resumable trainer for LOOM models."""

    def __init__(
        self,
        model: LoomForCausalLM,
        dataset: TokenDataset,
        config: TrainConfig,
        device: str | torch.device | None = None,
    ) -> None:
        self.model = model
        self.dataset = dataset
        self.config = config
        self.device = (
            torch.device(device) if device is not None else select_device(config.device)
        )
        self.out_dir = Path(config.out_dir)
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.out_dir / "log.jsonl"
        self.optimizer: torch.optim.AdamW | None = None
        self.start_step = 0
        self.latest_record: dict[str, Any] | None = None
        set_seed(config.seed)

    def _autocast(self) -> contextlib.AbstractContextManager:
        if self.config.amp and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _append_log(self, record: dict[str, Any]) -> None:
        with self.log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _checkpoint_extra(self) -> dict[str, Any]:
        return {
            "model_config": self.model.config.to_dict(),
            "train_config": self.config.to_dict(),
        }

    def _save(self, name: str, step: int) -> Path:
        return save_checkpoint(
            self.ckpt_dir / name,
            self.model,
            self.optimizer,
            step=step,
            extra=self._checkpoint_extra(),
        )

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        was_training = self.model.training
        self.model.eval()
        total_loss = 0.0
        total_ce = 0.0
        count = self.config.eval_batches
        for i in range(count):
            generator = make_generator(900_000_000 + i, self.config.seed)
            x, y = self.dataset.batch("val", self.config.batch_size, self.config.seq_len, generator)
            x = x.to(self.device)
            y = y.to(self.device)
            with self._autocast():
                out = self.model(x, y)
            total_loss += float(out.loss.detach().item())
            total_ce += float(out.ce_loss.detach().item())
        self.model.train(was_training)
        mean_loss = total_loss / count
        mean_ce = total_ce / count
        return {
            "val_loss": mean_loss,
            "val_ce_loss": mean_ce,
            "val_ppl": float(math.exp(min(20.0, mean_ce))),
        }

    def train(self) -> dict[str, Any]:
        cfg = self.config
        self.model.to(self.device)
        if self.optimizer is None:
            self.optimizer = build_optimizer(self.model, cfg)

        if cfg.resume:
            checkpoint = load_checkpoint(cfg.resume, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state"])
            if checkpoint.get("optimizer_state") is not None:
                self.optimizer.load_state_dict(checkpoint["optimizer_state"])
            self.start_step = int(checkpoint["step"])

        total_params = count_parameters(self.model)
        active_params = estimate_active_parameters(self.model.config)
        self._append_log(
            {
                "event": "start",
                "resume_from_step": self.start_step,
                "device": str(self.device),
                "total_params": total_params,
                "active_params": active_params,
            }
        )

        start_time = time.time()
        tokens_per_step = cfg.batch_size * cfg.seq_len * cfg.grad_accum
        self.model.train()
        last_loss: float | None = None
        end_step = cfg.total_steps
        if cfg.max_steps is not None:
            end_step = min(end_step, cfg.max_steps)

        for step in range(self.start_step, end_step):
            lr = lr_at(step, cfg)
            for group in self.optimizer.param_groups:
                group["lr"] = lr
            self.optimizer.zero_grad(set_to_none=True)
            ce_sum = 0.0
            aux_sum = 0.0
            for micro in range(cfg.grad_accum):
                data_step = step * cfg.grad_accum + micro
                generator = make_generator(data_step, cfg.seed)
                x, y = self.dataset.batch("train", cfg.batch_size, cfg.seq_len, generator)
                x = x.to(self.device, non_blocking=True)
                y = y.to(self.device, non_blocking=True)
                with self._autocast():
                    out = self.model(x, y)
                    loss = out.loss / cfg.grad_accum
                loss.backward()
                ce_sum += float(out.ce_loss.detach().item()) / cfg.grad_accum
                if out.aux_loss is not None:
                    aux_sum += float(out.aux_loss.detach().item()) / cfg.grad_accum
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
            self.optimizer.step()

            completed = step + 1
            last_loss = ce_sum + aux_sum
            elapsed = max(1e-9, time.time() - start_time)
            steps_done = completed - self.start_step
            record: dict[str, Any] = {
                "event": "step",
                "step": completed,
                "lr": lr,
                "loss": last_loss,
                "ce_loss": ce_sum,
                "aux_loss": aux_sum,
                "grad_norm": float(grad_norm.detach().item()) if torch.is_tensor(grad_norm) else float(grad_norm),
                "tokens": completed * tokens_per_step,
                "tokens_per_sec": (steps_done * tokens_per_step) / elapsed,
            }

            should_log = (
                cfg.log_interval > 0 and (completed % cfg.log_interval == 0 or completed == end_step)
            )
            if should_log:
                print(
                    f"[step {completed}/{cfg.total_steps}] loss={record['loss']:.4f} "
                    f"ce={record['ce_loss']:.4f} aux={record['aux_loss']:.4f} "
                    f"lr={lr:.2e} grad={record['grad_norm']:.2f} "
                    f"tok/s={record['tokens_per_sec']:.0f}",
                    flush=True,
                )

            if cfg.eval_interval > 0 and completed % cfg.eval_interval == 0:
                eval_metrics = self.evaluate()
                record.update(eval_metrics)
                print(
                    f"  eval: val_loss={eval_metrics['val_loss']:.4f} "
                    f"val_ppl={eval_metrics['val_ppl']:.2f}",
                    flush=True,
                )

            if should_log or "val_loss" in record:
                self._append_log(record)
            self.latest_record = record

            if cfg.save_interval > 0 and (
                completed % cfg.save_interval == 0 or completed == end_step
            ):
                if cfg.keep_step_checkpoints:
                    self._save(f"step_{completed:06d}.pt", completed)
                self._save("latest.pt", completed)

        final_step = max(self.start_step, end_step)
        if end_step > self.start_step:
            self._save("final.pt", final_step)
            self._save("latest.pt", final_step)
        final_eval = self.evaluate()
        summary = {
            "final_step": final_step,
            "last_train_loss": last_loss,
            "final_eval": final_eval,
            "total_params": total_params,
            "active_params": active_params,
            "device": str(self.device),
            "model_config": self.model.config.to_dict(),
            "train_config": cfg.to_dict(),
            "latest_checkpoint": str(self.ckpt_dir / "latest.pt"),
        }
        (self.out_dir / "summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return summary
