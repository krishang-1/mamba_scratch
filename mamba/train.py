"""Training loop: fp16 AMP with GradScaler and fp32 master weights, clipping, warmup + cosine, resumable checkpoints.

Data comes from `make_batch(split, index) -> (x, y)`, a pure function of the batch index (see mamba/data.py), so a
resumed run sees exactly the batches an uninterrupted run would have seen. The checkpoint holds model, optimiser,
scaler, all RNG states and the step.
"""
from __future__ import annotations

import math
import os
import random
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import RunConfig, TrainConfig, to_dict
from .data import IGNORE
from .eval import evaluate
from .utils import RunLogger, seed_everything, truncate_metrics

NO_DECAY_NAMES = ("A_log", "D")


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Decay matrices and embeddings; never A_log, D, norm scales or biases (1-D tensors)."""
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        leaf = name.rsplit(".", 1)[-1]
        (no_decay if p.ndim < 2 or leaf in NO_DECAY_NAMES else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Linear warmup to cfg.lr over warmup_steps, then cosine to lr * min_lr_frac, reached at step == cfg.steps (the last
    executed step is steps - 1, one tiny increment above it)."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    span = max(1, cfg.steps - cfg.warmup_steps)
    frac = min(1.0, (step - cfg.warmup_steps) / span)
    return cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * frac)))


def loss_fn(logits: Tensor, y: Tensor) -> Tensor:
    return F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), ignore_index=IGNORE)


def rng_state() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s: dict) -> None:
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if s["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def save_checkpoint(path: Path, model, opt, scaler, step: int) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "rng": rng_state(), "step": step}, tmp)
    os.replace(tmp, path)                      # a kill mid-save leaves the previous checkpoint intact


def load_checkpoint(path: Path, model, opt, scaler) -> int:
    ck = torch.load(path, map_location="cpu", weights_only=False)   # our own file: holds RNG tuples
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    set_rng_state(ck["rng"])
    return ck["step"]


def train(model: nn.Module, make_batch: Callable[[str, int], tuple[Tensor, Tensor]], cfg: TrainConfig, run: RunConfig,
          model_cfg=None, resume: bool = False, stop_at: int | None = None, device: str = "cpu") -> dict:
    """Train to cfg.steps (or stop_at, for tests). Returns the last eval metrics."""
    seed_everything(cfg.seed)
    model.to(device)
    use_amp = cfg.amp and device.startswith("cuda")
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=cfg.betas)
    scaler = torch.amp.GradScaler(device.split(":")[0], enabled=use_amp)
    out_dir = Path(run.out_dir) / run.name
    ckpt = out_dir / "ckpt.pt"
    step = 0
    if resume and ckpt.exists():
        step = load_checkpoint(ckpt, model, opt, scaler)
        model.to(device)
    last_eval: dict = {}
    end = cfg.steps if stop_at is None else min(cfg.steps, stop_at)
    metrics = out_dir / "metrics.jsonl"
    resuming = resume and metrics.exists()
    if resuming:
        truncate_metrics(metrics, step)        # step = 0 when no checkpoint was written: start the log again
    with RunLogger(run, resume=resuming, train=cfg, **({"model": model_cfg} if model_cfg else {})) as log:
        model.train()
        while step < end:
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            x, y = (t.to(device) for t in make_batch("train", step))
            with torch.autocast(device.split(":")[0], dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % cfg.log_every == 0 or step == end:
                log.log(step, loss=loss.detach(), lr=lr_at(step - 1, cfg), grad_norm=gnorm, loss_scale=scaler.get_scale() if use_amp else 1.0)
            if step % cfg.eval_every == 0 or step == end:
                last_eval = evaluate(model, lambda i: make_batch("eval", i), cfg.eval_batches, device, use_amp)
                log.log(step, **{f"eval_{k}": v for k, v in last_eval.items()})
                model.train()
            if step % cfg.ckpt_every == 0 or step == end:
                save_checkpoint(ckpt, model, opt, scaler, step)
    if not last_eval:                          # resumed a run that had already finished: report its final state
        last_eval = evaluate(model, lambda i: make_batch("eval", i), cfg.eval_batches, device, use_amp)
    return last_eval


def upload_checkpoint(path: str, repo_id: str) -> None:
    """Optional Hugging Face upload. Off by default (never called by the training loop); the token comes from the
    environment variable HF_TOKEN and is never read from a file or printed."""
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError("set HF_TOKEN in the environment to upload")
    from huggingface_hub import HfApi
    HfApi(token=token).upload_file(path_or_fileobj=path, path_in_repo=Path(path).name, repo_id=repo_id)
