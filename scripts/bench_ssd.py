"""SSD benchmark on a GPU: forward and forward+backward time and peak extra memory for ssd_scan (torch), the SSD Triton kernel, and the Mamba-1 kernel
at matched state size (d = h p channels, the same n: each carries b x d x n state). fp32. Not a claim about other GPUs or shapes.

    python scripts/bench_ssd.py OUT.json [--repeats 20] [--backends ssd_kernel ...]

Per case: 3 warm-up calls, then the median of --repeats timed calls with torch.cuda.synchronize on both sides, min and max; peak memory above the inputs
(reset per case); out-of-memory is recorded as a result. Shapes: b 2, h 8, p 64 (d 512), n in {16, 64}, l in {256, 1024, 4096}, chunk 64.
SSD and Mamba-1 are different layers (one scalar decay per head and B, C shared across heads, against a decay per channel and state), so the
comparison is of cost at equal state size, not of equivalent computations.
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mamba.ssd import ssd_scan, ssd_scan_triton
from mamba.ssm_triton import selective_scan_triton


def ssd_inputs(b, l, h, p, n):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(b, l, h, p, device="cuda", generator=g)
    dt = torch.exp(torch.empty(b, l, h, device="cuda").uniform_(-5, -1, generator=g))
    A = -torch.exp(torch.empty(h, device="cuda").uniform_(-1, 1, generator=g))
    B, C = torch.randn(b, l, n, device="cuda", generator=g), torch.randn(b, l, n, device="cuda", generator=g)
    D = torch.randn(h, device="cuda", generator=g)
    return [t.requires_grad_() for t in (x, dt, A, B, C, D)]


def mamba1_inputs(b, l, d, n):
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(b, l, d, device="cuda", generator=g)
    delta = torch.exp(torch.empty(b, l, d, device="cuda").uniform_(-5, -1, generator=g))
    A = -torch.arange(1, n + 1.0, device="cuda").repeat(d, 1)
    B, C = torch.randn(b, l, n, device="cuda", generator=g), torch.randn(b, l, n, device="cuda", generator=g)
    D = torch.randn(d, device="cuda", generator=g)
    return [t.requires_grad_() for t in (x, delta, A, B, C, D)]


def measure(fn, args, repeats, backward):
    def once():
        for t in args:
            t.grad = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y, H = fn(*args)
        if backward:
            (y.sum() + H.sum()).backward()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    try:
        for _ in range(3):
            once()
        for t in args:
            t.grad = None
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        ts = [once() for _ in range(repeats)]
        return {"median_ms": 1e3 * statistics.median(ts), "min_ms": 1e3 * min(ts), "max_ms": 1e3 * max(ts), "repeats": repeats,
                "peak_extra_MiB": (torch.cuda.max_memory_allocated() - base) / 2**20}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"oom": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--backends", nargs="+", default=["ssd_torch", "ssd_kernel", "mamba1_kernel"], help="the tile sweep times ssd_kernel only")
    a = ap.parse_args()
    import triton
    from mamba.ssm_triton import _launch_params
    b, h, p, chunk = 2, 8, 64, 64
    rows = []
    for n in (16, 64):
        for l in (256, 1024, 4096):
            ssd = ssd_inputs(b, l, h, p, n)
            m1 = mamba1_inputs(b, l, h * p, n)
            cases = {"ssd_torch": (lambda *t: ssd_scan(*t, chunk=chunk), ssd), "ssd_kernel": (lambda *t: ssd_scan_triton(*t, chunk=chunk), ssd),
                     "mamba1_kernel": (selective_scan_triton, m1)}
            for name, (fn, args) in ((k, v) for k, v in cases.items() if k in a.backends):
                for bwd in (False, True):
                    r = {"backend": name, "pass": "fwd+bwd" if bwd else "fwd", "b": b, "l": l, "h": h, "p": p, "d": h * p, "n": n, **measure(fn, args, a.repeats, bwd)}
                    rows.append(r)
                    print(r, flush=True)
            del ssd, m1
            torch.cuda.empty_cache()
    meta = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__, "dtype": "fp32",
            "chunk": chunk, "mamba1_launch_n16": _launch_params(16), "mamba1_launch_n64": _launch_params(64), "warmup": 3, "repeats": a.repeats, "backends": a.backends,
            "ssd_settings": __import__("mamba.ssd_triton", fromlist=["_settings"])._settings(),
            "timing": "perf_counter around the call (and backward) with cuda synchronize on both sides; median, min, max"}
    pathlib.Path(a.out).write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))


if __name__ == "__main__":
    main()
