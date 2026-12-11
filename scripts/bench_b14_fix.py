"""Speed cost of the B14 fix: one training step (forward, backward, AdamW) with the old and the fixed mixer, kernel scan, fp16 AMP, on the GPU.

    .venv\\Scripts\\python.exe scripts\\bench_b14_fix.py OUT.json [--steps 60] [--device cuda]

Shapes: the E1 model (d=64, 2 layers, L=256, batch 64, vocab 16) and the E5 model (d=256, 4 layers, L=512, batch 32, vocab 4096). Old and fixed are
interleaved (old, fixed, old, fixed) and the median of each step time is reported, so a drifting clock does not favour one.
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from diagnose_fp16 import legacy_mixer_forward
from mamba import MambaConfig, MambaLM
from mamba.block import MambaMixer
from mamba.train import loss_fn

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--steps", type=int, default=60)
ap.add_argument("--device", default="cuda")
ap.add_argument("--shapes", nargs="+", default=None, help="subset of the shape names (default all)")
a = ap.parse_args()
dev = a.device
fixed = MambaMixer.forward
SHAPES = {"e1_d64_L256_b64": dict(d_model=64, n_layer=2, vocab_size=16, L=256, b=64), "e5_d256_L512_b32": dict(d_model=256, n_layer=4, vocab_size=4096, L=512, b=32)}


def time_steps(cfg, L, b, forward):
    MambaMixer.forward = forward
    torch.manual_seed(0)
    model = MambaLM(MambaConfig(scan="kernel" if dev == "cuda" else "fast", **cfg)).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler(dev, enabled=dev == "cuda")
    ids = torch.randint(0, cfg["vocab_size"], (b, L), device=dev)
    times = []
    for i in range(a.steps + 10):
        if dev == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.autocast(dev, dtype=torch.float16, enabled=dev == "cuda"):
            logits = model(ids)
        scaler.scale(loss_fn(logits, ids)).backward()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        if dev == "cuda":
            torch.cuda.synchronize()
        if i >= 10:
            times.append(time.perf_counter() - t)
    peak = torch.cuda.max_memory_allocated() / 2**20 if dev == "cuda" else None
    return statistics.median(times) * 1000, peak


out = {}
for name, s in SHAPES.items():
    if a.shapes and name not in a.shapes:
        continue
    cfg = {k: v for k, v in s.items() if k not in ("L", "b")}
    runs = {"old": [], "fixed": []}
    for rep in range(2):
        for tag, fwd in (("old", legacy_mixer_forward), ("fixed", fixed)):
            if dev == "cuda":
                torch.cuda.reset_peak_memory_stats()
            runs[tag].append(time_steps(cfg, s["L"], s["b"], fwd))
    old, new = [r[0] for r in runs["old"]], [r[0] for r in runs["fixed"]]
    out[name] = {"old_ms_per_step": old, "fixed_ms_per_step": new, "ratio_fixed_over_old_best": min(new) / min(old), "peak_MiB_old": runs["old"][-1][1], "peak_MiB_fixed": runs["fixed"][-1][1]}
MambaMixer.forward = fixed
pathlib.Path(a.out).write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
