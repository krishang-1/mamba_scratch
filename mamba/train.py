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
SCALE_CHECK_EVERY = 50     # steps between loss-scale checks; see the comment in train()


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


FP16_MAX = 65504.0


class HeadroomProbe:
    """Largest |value| of every module output, of the input of every `out_proj` and of the logits, as a fraction of the fp16 maximum, with its dtype.
    Forward hooks only read (amax of a detached tensor), so a probed step computes exactly what an unprobed one does. B14: the tensor that overflowed was
    not a module output but the input of `out_proj` (the gated product), hence the pre-hook."""

    def __init__(self, model: nn.Module):
        self.active, self._seen = False, []
        for name, m in model.named_modules():
            if name:
                m.register_forward_hook(lambda mod, inp, out, n=name: self._add(n, out))
            if name.endswith("out_proj"):
                m.register_forward_pre_hook(lambda mod, inp, n=name: self._add(n + ".input", inp))

    def _add(self, name: str, t) -> None:
        if not self.active:
            return
        for i, x in enumerate(t if isinstance(t, (tuple, list)) else (t,)):
            if isinstance(x, Tensor) and x.is_floating_point() and x.numel():
                self._seen.append((name if i == 0 else f"{name}[{i}]", str(x.dtype).removeprefix("torch."), x.detach().abs().amax()))

    def start(self) -> None:
        self.active, self._seen = True, []

    def finish(self, logits: Tensor) -> dict:
        """{name: [dtype, max |value| / 65504]}; one device sync for all tensors. Names that repeat keep their largest value."""
        self._add("logits", logits)
        self.active = False
        vals = torch.stack([v.float() for _, _, v in self._seen]).tolist()
        out: dict = {}
        for (name, dtype, _), v in zip(self._seen, vals):
            if name not in out or v / FP16_MAX > out[name][1]:
                out[name] = [dtype, v / FP16_MAX]
        self._seen = []
        return out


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
    start = step
    last_eval: dict = {}
    end = cfg.steps if stop_at is None else min(cfg.steps, stop_at)
    metrics = out_dir / "metrics.jsonl"
    resuming = resume and metrics.exists()
    if resuming:
        truncate_metrics(metrics, step)        # step = 0 when no checkpoint was written: start the log again
    probe = HeadroomProbe(model) if cfg.headroom_every else None
    stopped = False
    last_loss = last_gnorm = float("nan")
    with RunLogger(run, resume=resuming, train=cfg, **({"model": model_cfg} if model_cfg else {})) as log:
        model.train()
        while step < end:
            # B14: a healthy fp16 loss scale never goes below 1. Below it, the scaler is halving on every step because the forward pass keeps overflowing.
            # Left alone it falls below 2^-128 (2.9e-39), where 1/scale is inf in fp32: the scaled gradients of a step whose forward happens to be finite are all 0,
            # GradScaler tests for non-finite values BEFORE it multiplies by 1/scale, finds none, and 0 * inf = NaN is written into every weight and Adam state
            # (tests/test_train.py). So stop (weights still finite) instead of running on. Checking every SCALE_CHECK_EVERY steps keeps the sync off most steps;
            # from a scale of 1 it takes 128 halvings to reach 2^-128, so a check every 50 steps cannot miss it.
            if (step % SCALE_CHECK_EVERY == 0 or step == start) and scaler.get_scale() < 1.0:
                stopped = True
                log.log(step, loss=last_loss, lr=lr_at(max(step - 1, 0), cfg), grad_norm=last_gnorm, loss_scale=scaler.get_scale(), stopped_loss_scale_below_1=1)
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step, cfg)
            x, y = (t.to(device) for t in make_batch("train", step))
            probing = probe is not None and step % cfg.headroom_every == 0
            if probing:
                probe.start()
            with torch.autocast(device.split(":")[0], dtype=torch.float16, enabled=use_amp):
                logits = model(x)
            headroom = probe.finish(logits) if probing else None
            loss = loss_fn(logits, y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gnorm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            last_loss, last_gnorm = loss.detach(), gnorm
            step += 1
            if headroom is not None:               # the forward pass of the step just taken
                log.log(step, fp16_headroom=headroom)
            if step % cfg.log_every == 0 or step == end:
                log.log(step, loss=loss.detach(), lr=lr_at(step - 1, cfg), grad_norm=gnorm, loss_scale=scaler.get_scale() if use_amp else 1.0)
            if step % cfg.eval_every == 0 or step == end:
                last_eval = evaluate(model, lambda i: make_batch("eval", i), cfg.eval_batches, device, use_amp)
                log.log(step, **{f"eval_{k}": v for k, v in last_eval.items()})
                model.train()
            if step % cfg.ckpt_every == 0 or step == end:
                save_checkpoint(ckpt, model, opt, scaler, step)
        if stopped:                            # score and save the last finite weights; the caller sees the stop in the returned dict
            last_eval = {**evaluate(model, lambda i: make_batch("eval", i), cfg.eval_batches, device, use_amp), "stopped_loss_scale_below_1_at_step": step}
            log.log(step, **{f"eval_{k}": v for k, v in last_eval.items()})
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
