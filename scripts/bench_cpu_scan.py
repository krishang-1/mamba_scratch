"""CPU timing of forward+backward: reference vs fast scan, and a chunk-size sweep. Saves JSON next to the printout.

    .venv\\Scripts\\python.exe scripts\\bench_cpu_scan.py
"""
import json
import statistics
import sys
import time

import torch

sys.path.insert(0, ".")
from mamba.ssm_ref import selective_scan_ref
from mamba.ssm_scan import selective_scan_fast

torch.manual_seed(0)
b, d, n = 1, 128, 16   # d_inner of a d_model=64 layer


def make(l):
    x = torch.randn(b, l, d)
    delta = torch.exp(torch.empty(b, l, d).uniform_(-7, -2))
    A = -torch.arange(1, n + 1.0).repeat(d, 1)
    return [t.requires_grad_() for t in (x, delta, A, torch.randn(b, l, n), torch.randn(b, l, n), torch.randn(d))]


def time_it(fn, args, repeats):
    ts = []
    for _ in range(repeats + 1):          # first call is a warm-up
        t0 = time.perf_counter()
        y, h = fn(*args)
        (y.sum() + h.sum()).backward()
        ts.append(time.perf_counter() - t0)
    ts = ts[1:]
    return statistics.median(ts), min(ts), max(ts)


out = {"config": {"b": b, "d": d, "n": n, "threads": torch.get_num_threads(), "torch": torch.__version__}, "vs_ref": [], "chunk_sweep": []}
for l in (256, 1024, 4096):
    args = make(l)
    r = time_it(selective_scan_ref, args, 3)
    f = time_it(selective_scan_fast, args, 3)
    out["vs_ref"].append({"L": l, "ref_s": r, "fast_s": f, "speedup": r[0] / f[0]})
    print(f"L={l:5d}  ref {r[0]:.3f}s [{r[1]:.3f},{r[2]:.3f}]  fast(chunk=64) {f[0]:.3f}s [{f[1]:.3f},{f[2]:.3f}]  x{r[0] / f[0]:.1f}", flush=True)
args = make(4096)
for K in (8, 16, 32, 64, 128, 256, 512):
    t = time_it(lambda *a: selective_scan_fast(*a, chunk=K), args, 3)
    out["chunk_sweep"].append({"chunk": K, "median_s": t[0], "min_s": t[1], "max_s": t[2]})
    print(f"chunk {K:4d}: {t[0]:.3f}s [{t[1]:.3f},{t[2]:.3f}]", flush=True)
json.dump(out, open("notes/bench_cpu_scan.json", "w"), indent=1)
