"""Bug B14: find the first non-finite tensor in an E1 Mamba run that went NaN under fp16 AMP.

Re-runs one E1 configuration (default: Mamba, lr 1e-3, seed 1, the run that collapsed at about step 5.6K) with the same loop as mamba/train.py plus
read-only probes (they change no value, only read it), then stops at the first overflow streak and writes report.json.

    .venv\\Scripts\\python.exe scripts\\diagnose_fp16.py --scan kernel --out runs\\b14\\kernel

Probes, all from step --from-step on:
  * every module's output (forward) and the gradient that reaches each of those outputs (backward): count of non-finite values, largest finite |value|, dtype
  * the scan's inputs (x, delta, A, B, C), its outputs (y, h_last) and the gradients of all of them (the kernel's backward is a black box to autograd:
    "gy finite but a gradient of its inputs not" is a kernel-backward fault)
  * every parameter gradient after backward (still multiplied by the loss scale)
  * per step: loss, loss scale before/after, whether the optimizer step was skipped.
A "streak" is --streak consecutive skipped steps. The report names, in call order, the first non-finite tensor of the forward pass and of the backward
pass at the first skipped step, with the history of that tensor's magnitude. At the first step whose forward pass was non-finite, the weights and batch
are saved and the forward is repeated in fp32 (no autocast) to give the magnitudes the fp16 tensor could not hold.
"""
import argparse
import collections
import json
import pathlib
import sys
import time

import torch
from torch import Tensor, nn

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mamba import MambaConfig, MambaLM
from mamba.config import TrainConfig
from mamba.data import InductionTask, induction_batch
from mamba.ssm import SelectiveSSM
from mamba.train import loss_fn, lr_at, param_groups, save_checkpoint
from mamba.utils import seed_everything

SCHEDULE_STEPS = 50_000        # the lr schedule of the E1 run being reproduced; --max-steps only stops earlier
BATCH = 64


class Probe:
    """Records (name, dtype, n_nonfinite, max finite |value|) for forward outputs and backward gradients; one device sync per step (flush)."""

    def __init__(self, model: nn.Module, ring: int = 400):
        self.active = False
        self._fwd, self._bwd = [], []                 # (name, dtype, tensor[2]) in call order
        self.ring = collections.deque(maxlen=ring)    # per step: dict with fwd/bwd stats
        for name, m in model.named_modules():
            if name:
                m.register_forward_hook(self._module_hook(name))
            if isinstance(m, SelectiveSSM):
                m.scan = self._wrap_scan(name, m.scan)

    def _stat(self, t: Tensor) -> Tensor:
        t = t.detach()
        ok = torch.isfinite(t)
        return torch.stack([(~ok).sum().float(), torch.where(ok, t.abs(), torch.zeros_like(t)).max().float()])

    def _rec(self, store: list, name: str, t: Tensor) -> None:
        if t is None:                                 # a gradient hook gets None for an output that does not reach the loss
            return
        store.append((name, str(t.dtype).replace("torch.", ""), self._stat(t)))

    def track(self, name: str, t: Tensor) -> None:
        """Forward stats now, and a hook that records the gradient arriving at t during backward."""
        if self.active:
            self._rec(self._fwd, name, t)
            if t.requires_grad:
                t.register_hook(lambda g: self._rec(self._bwd, name + ".grad", g))

    def _module_hook(self, name):
        def hook(mod, inp, out):
            t = out if isinstance(out, Tensor) else next((o for o in out if isinstance(o, Tensor)), None)
            if t is not None:
                self.track(name, t)
        return hook

    def _wrap_scan(self, name, scan):
        def wrapped(x, delta, A, B, C, D, *a, **k):
            for tag, t in (("x", x), ("delta", delta), ("A", A), ("B", B), ("C", C)):
                self.track(f"{name}.scan_in.{tag}", t)
            y, h = scan(x, delta, A, B, C, D, *a, **k)
            self.track(f"{name}.scan_out.y", y)
            self.track(f"{name}.scan_out.h_last", h)
            return y, h
        return wrapped

    def begin(self, active: bool) -> None:
        self.active = active
        self._fwd, self._bwd = [], []

    def param_grads(self, model: nn.Module) -> None:
        if self.active:
            for n, p in model.named_parameters():
                if p.grad is not None:
                    self._rec(self._bwd, "param_grad." + n, p.grad)

    def flush(self) -> dict:
        """One sync: returns {'fwd': [(name, dtype, n_nonfinite, max)], 'bwd': [...]} in call order."""
        out = {}
        for key, store in (("fwd", self._fwd), ("bwd", self._bwd)):
            if store:
                v = torch.stack([s for _, _, s in store]).cpu().tolist()
                out[key] = [(n, d, int(a), b) for (n, d, _), (a, b) in zip(store, v)]
            else:
                out[key] = []
        self._fwd, self._bwd = [], []
        return out


def first_nonfinite(entries):
    return next(((n, d, c, m) for n, d, c, m in entries if c > 0), None)


def history(ring, name, kind):
    """(step, n_nonfinite, max finite |value|) of one tensor over the recorded steps."""
    out = []
    for r in ring:
        for n, d, c, m in r[kind]:
            if n == name:
                out.append((r["step"], c, m))
    return out


def run(a) -> dict:
    task = InductionTask(seq_len=256, vocab=16)
    mcfg = MambaConfig(d_model=64, n_layer=2, vocab_size=task.vocab, scan=a.scan)
    torch.manual_seed(a.seed)
    model = MambaLM(mcfg)
    cfg = TrainConfig(steps=SCHEDULE_STEPS, batch_size=BATCH, lr=a.lr, weight_decay=0.0, warmup_steps=100, seed=a.seed, amp=bool(a.amp))
    seed_everything(cfg.seed)
    model.to(a.device)
    dev = a.device.split(":")[0]
    opt = torch.optim.AdamW(param_groups(model, cfg.weight_decay), lr=cfg.lr, betas=cfg.betas)
    scaler = torch.amp.GradScaler(dev, enabled=bool(a.amp))
    probe = Probe(model)
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    events, saved, tables, ring = [], [], [], probe.ring
    n_skipped, streak, t0, status, first_fwd_step = 0, 0, time.time(), "max_steps", None
    step = 0
    while step < a.max_steps:
        if time.time() - t0 > a.max_seconds:
            status = "max_seconds"
            break
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        probe.begin(step >= a.from_step)
        x, y = (t.to(a.device) for t in induction_batch(task, BATCH, a.seed, "train", step))
        with torch.autocast(dev, dtype=torch.float16, enabled=bool(a.amp)):
            logits = model(x)
        probe.track("logits", logits)                 # MambaLM computes them in a method, not a module, so no hook sees them
        loss = loss_fn(logits, y)
        probe.track("loss", loss)
        scale0 = scaler.get_scale() if a.amp else 1.0
        scaler.scale(loss).backward()
        probe.param_grads(model)
        scaler.unscale_(opt)
        gnorm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        scaler.step(opt)
        scaler.update()
        scale1 = scaler.get_scale() if a.amp else 1.0
        opt.zero_grad(set_to_none=True)
        step += 1                                   # step = number of steps done; this one was index step-1, as in train()
        skipped = scale1 < scale0
        if probe.active:
            r = probe.flush()
            r.update(step=step, scale=scale0, loss=float(loss.detach()), grad_norm=float(gnorm), skipped=skipped)
            ring.append(r)
            if step % 100 == 0:
                tables.append({"step": step, "scale": scale0, "tensors": {n: [d, m] for n, d, c, m in r["fwd"]}})
            bad_f, bad_b = [e for e in r["fwd"] if e[2] > 0], [e for e in r["bwd"] if e[2] > 0]
            if skipped or bad_f or bad_b:
                events.append({"step": step, "scale": scale0, "skipped": skipped, "loss": float(loss.detach()), "first_fwd_nonfinite": bad_f[:3], "n_fwd_nonfinite": len(bad_f),
                               "first_bwd_nonfinite": bad_b[:3], "n_bwd_nonfinite": len(bad_b)})
                if bad_f and first_fwd_step is None:
                    first_fwd_step = step
                    saved.append(save_event(model, x, y, scale0, step, out, probe, a))
                elif skipped and not bad_f and len(saved) < 2:
                    saved.append(save_event(model, x, y, scale0, step, out, probe, a, tag="backward_only"))
            if step >= a.from_step and step % a.ckpt_every == 0:
                save_checkpoint(out / f"ckpt_{step:05d}.pt", model, opt, scaler, step)
        n_skipped += skipped
        streak = streak + 1 if skipped else 0
        if streak >= a.streak:
            status = "streak"
            break
        if any(not torch.isfinite(p).all() for p in model.parameters()):
            status = "nonfinite_parameters"
            break
    return summarise(a, status, step, n_skipped, events, saved, tables, list(ring), time.time() - t0, first_fwd_step)


def save_event(model, x, y, scale, step, out, probe, a, tag="forward") -> dict:
    """Weights and batch of a skipped step (the weights are those the step started from: a skipped step does not change them), plus an fp32 forward of it."""
    torch.save({"model": model.state_dict(), "x": x.cpu(), "y": y.cpu(), "step": step, "scale": scale}, out / f"event_{tag}_{step:05d}.pt")
    probe.begin(True)
    with torch.no_grad():
        model(x)                                    # fp32: no autocast
    fp32 = probe.flush()["fwd"]
    probe.begin(False)
    return {"tag": tag, "step": step, "fp32_forward_max_abs": {n: [d, m] for n, d, c, m in fp32}, "fp32_forward_nonfinite": [n for n, d, c, m in fp32 if c > 0]}


def summarise(a, status, step, n_skipped, events, saved, tables, ring, seconds, first_fwd_step) -> dict:
    first_skip = next((e for e in events if e["skipped"]), None)
    keys = ["loss", "logits", "layers.0.mixer.ssm.scan_out.y", "layers.1.mixer.ssm.scan_out.y", "layers.0.mixer.ssm.scan_in.delta", "layers.1.mixer.ssm.scan_in.delta",
            "layers.0.mixer.ssm.scan_out.h_last", "layers.1.mixer.ssm.scan_out.h_last"]
    hist = {}
    if first_skip is not None:
        names = {e[0] for e in first_skip["first_fwd_nonfinite"][:1]} | {e[0] for e in first_skip["first_bwd_nonfinite"][:1]}
        for n in list(names) + keys:
            hist[n] = {"fwd": history(ring, n, "fwd")[-60:], "bwd": history(ring, n, "bwd")[-60:]}
    rep = {"args": vars(a), "status": status, "steps_done": step, "skipped_steps_total": int(n_skipped), "first_skipped_step": first_skip["step"] if first_skip else None,
           "first_forward_nonfinite_step": first_fwd_step, "first_skipped_event": first_skip, "events_first_40": events[:40], "n_events": len(events),
           "event_replays": saved, "magnitude_history_last_60_steps": hist, "tables_every_100": tables, "seconds": round(seconds, 1)}
    (pathlib.Path(a.out) / "report.json").write_text(json.dumps(rep))
    (pathlib.Path(a.out) / "ring_last_400_steps.json").write_text(json.dumps(ring))
    print(json.dumps({k: rep[k] for k in ("status", "steps_done", "skipped_steps_total", "first_skipped_step", "first_forward_nonfinite_step", "seconds")}), flush=True)
    return rep


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", default="kernel")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--from-step", type=int, default=4000)
    ap.add_argument("--max-steps", type=int, default=15000)
    ap.add_argument("--max-seconds", type=float, default=600.0)
    ap.add_argument("--streak", type=int, default=8)
    ap.add_argument("--ckpt-every", type=int, default=250)
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
