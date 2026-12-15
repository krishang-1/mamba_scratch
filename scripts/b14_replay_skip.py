"""B14 follow-up: why did the weights go NaN when GradScaler should skip every non-finite step?

CPU replay of the loop in mamba/train.py (the same calls in the same order, nothing added that changes a value) with the OLD mixer (legacy forward), fp16 autocast
on CPU and a CPU GradScaler, from the checkpoint the B14 run saved at step 5,000 (before its overflow at step 5,165 on the T4). Per step it records
found_inf (read after unscale_), whether optimizer.step ran (Adam's step counter), the loss scale before and after, the loss and the gradient norm, and the first
parameter or Adam state that is non-finite after the step.

    .venv\\Scripts\\python.exe scripts\\b14_replay_skip.py replay CKPT OUT.json [--max-steps 400] [--from-event EVENT.pt]
    .venv\\Scripts\\python.exe scripts\\b14_replay_skip.py sweep CKPT OUT.json

`replay` (started on the T4 overflow step, stopped by hand without output: not completed, REPORT 8.6) stops after --streak consecutive skipped steps or when a parameter goes non-finite. `sweep` takes the healthy step-5,000 state and applies ONE optimizer step
at each of a list of loss scales (from 65536 down to 0) on a fixed batch, to see which scale makes a non-skipped step write NaN.
--from-event loads the weights of the saved overflow step (5,165) instead of the step-5,000 weights (Adam state and scaler from the checkpoint).
"""
import argparse
import json
import pathlib
import sys

import torch
from torch import nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from diagnose_fp16 import BATCH, TASKS, legacy_mixer_forward
from mamba import MambaConfig, MambaLM
from mamba.block import MambaMixer
from mamba.config import TrainConfig
from mamba.train import loss_fn, lr_at, param_groups

TASK, MAKE, SCHEDULE, WD, LR, SEED = TASKS["e1"]


def build(ckpt: str, event: str | None):
    MambaMixer.forward = legacy_mixer_forward
    model = MambaLM(MambaConfig(d_model=64, n_layer=2, vocab_size=TASK.vocab, scan="fast"))
    cfg = TrainConfig(steps=SCHEDULE, batch_size=BATCH, lr=LR, weight_decay=WD, warmup_steps=100, seed=SEED, amp=True)
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=cfg.betas)
    scaler = torch.amp.GradScaler("cpu", enabled=True)
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["opt"])
    scaler.load_state_dict(ck["scaler"])
    if event:
        ev = torch.load(event, map_location="cpu", weights_only=False)
        model.load_state_dict(ev["model"])          # weights of step ev["step"]; Adam moments are those of step 5,000 (an approximation, 165 steps older)
        scaler._init_scale = float(ev["scale"])
        return model, opt, scaler, cfg, ev["step"]
    return model, opt, scaler, cfg, ck["step"]


def adam_step_counter(opt) -> float:
    return float(next(iter(opt.state.values()))["step"])


def first_nonfinite(model, opt):
    """First (kind, name) in model.named_parameters order whose value, Adam exp_avg or exp_avg_sq is non-finite, or None."""
    for name, p in model.named_parameters():
        if not torch.isfinite(p).all():
            return ["param", name]
        st = opt.state.get(p, {})
        for k in ("exp_avg", "exp_avg_sq"):
            if k in st and not torch.isfinite(st[k]).all():
                return [k, name]
    return None


def one_step(model, opt, scaler, cfg, step, x, y, scale_override=None):
    """Exactly the body of mamba/train.py's loop. Returns the record of the step."""
    if scale_override is not None:
        scaler._init_scale = float(scale_override)             # the scale tensor is created lazily from _init_scale at the first scaler.scale()
    for g in opt.param_groups:
        g["lr"] = lr_at(step, cfg)
    n0 = adam_step_counter(opt)
    scale0 = scaler.get_scale()
    with torch.autocast("cpu", dtype=torch.float16, enabled=True):
        logits = model(x)
    loss = loss_fn(logits, y)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    found = sum(float(v.item()) for v in scaler._per_optimizer_states[id(opt)]["found_inf_per_device"].values())
    gnorm_pre_clip_nonfinite = any(not torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    gnorm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    return {"step": step, "loss": float(loss.detach()), "scale_before": scale0, "found_inf": found, "grads_nonfinite_after_unscale": gnorm_pre_clip_nonfinite,
            "grad_norm_after_clip_call": float(gnorm), "optimizer_step_ran": adam_step_counter(opt) > n0, "scale_after": scaler.get_scale(),
            "logits_nonfinite": int((~torch.isfinite(logits.detach().float())).sum()), "first_nonfinite_state": first_nonfinite(model, opt)}


def replay(a):
    model, opt, scaler, cfg, step = build(a.ckpt, a.from_event)
    rows, streak = [], 0
    end = step + a.max_steps
    while step < end:
        x, y = MAKE(TASK, BATCH, SEED, "train", step)
        r = one_step(model, opt, scaler, cfg, step, x, y)
        rows.append(r)
        step += 1
        streak = streak + 1 if r["found_inf"] else 0
        if r["first_nonfinite_state"] or streak >= a.streak:
            break
    skipped = [r["step"] for r in rows if r["found_inf"]]
    out = {"start_step": rows[0]["step"], "end_step": rows[-1]["step"], "n_steps": len(rows), "n_skipped": len(skipped), "first_skipped_step": skipped[0] if skipped else None,
           "ended_because": "nonfinite_state" if rows[-1]["first_nonfinite_state"] else ("streak" if streak >= a.streak else "max_steps"),
           "n_steps_ran_optimizer_with_found_inf": sum(1 for r in rows if r["found_inf"] and r["optimizer_step_ran"]),
           "from_event": a.from_event, "rows": rows}
    pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "rows"})
    for r in rows[-25:]:
        print(r)


def sweep(a):
    scales = [65536.0, 8192.0, 1.0, 1e-3, 1e-6, 1e-9, 1e-12, 1e-20, 1e-30, 1e-35, 1e-38, 1e-40, 1e-44, 1e-45, 0.0]
    x, y = MAKE(TASK, BATCH, SEED, "train", 5000)
    rows = []
    for s in scales:
        model, opt, scaler, cfg, step = build(a.ckpt, a.from_event)
        r = one_step(model, opt, scaler, cfg, step, x, y, scale_override=s)
        rows.append(r)
        print({k: r[k] for k in ("scale_before", "loss", "found_inf", "grads_nonfinite_after_unscale", "grad_norm_after_clip_call", "optimizer_step_ran", "first_nonfinite_state")})
    pathlib.Path(a.out).write_text(json.dumps({"rows": rows}, indent=1))


ap = argparse.ArgumentParser()
ap.add_argument("mode", choices=["replay", "sweep"])
ap.add_argument("ckpt")
ap.add_argument("out")
ap.add_argument("--max-steps", type=int, default=400)
ap.add_argument("--streak", type=int, default=30)
ap.add_argument("--from-event", default=None)
a = ap.parse_args()
{"replay": replay, "sweep": sweep}[a.mode](a)
