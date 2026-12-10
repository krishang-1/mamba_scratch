"""Forward+backward time and peak memory of the three scan backends on a GPU, L from 256 to 16384.

    .venv\\Scripts\\python.exe scripts\\bench_scan.py --out runs\\bench_scan

Warm-up, torch.cuda.synchronize(), median over repeats with min/max, peak memory reset per case, out-of-memory
recorded as a result. Writes bench_scan.json, bench_scan.md and bench_scan.png.
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mamba.ssm import SCANS


def make(b, l, d, n, dev):
    g = torch.Generator(device=dev).manual_seed(0)
    x = torch.randn(b, l, d, device=dev, generator=g)
    delta = torch.exp(torch.empty(b, l, d, device=dev).uniform_(-7, -2.3, generator=g))
    A = -torch.arange(1, n + 1.0, device=dev).repeat(d, 1)
    B, C = torch.randn(b, l, n, device=dev, generator=g), torch.randn(b, l, n, device=dev, generator=g)
    D = torch.randn(d, device=dev, generator=g)
    return [t.requires_grad_() for t in (x, delta, A, B, C, D)]


def measure(fn, args, repeats, warmup=1):
    def once():
        for t in args:
            t.grad = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        y, h = fn(*args)
        (y.float().sum() + h.sum()).backward()
        torch.cuda.synchronize()
        return time.perf_counter() - t0

    try:
        for _ in range(warmup):
            once()
        for t in args:
            t.grad = None                  # warm-up grads would otherwise sit in the baseline and be freed inside the timed call
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()     # now: only the inputs
        ts = [once() for _ in range(repeats)]
        return {"median_s": statistics.median(ts), "min_s": min(ts), "max_s": max(ts), "repeats": repeats,
                "peak_extra_MiB": (torch.cuda.max_memory_allocated() - base) / 2**20}
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {"oom": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bench_scan")
    ap.add_argument("--b", type=int, default=2)
    ap.add_argument("--d", type=int, default=512)
    ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--lengths", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--backends", nargs="+", default=["ref", "fast", "kernel"])
    ap.add_argument("--max-ref-length", type=int, default=4096, help="the sequential reference is very slow beyond this")
    a = ap.parse_args()
    dev = "cuda"
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for l in a.lengths:
        args = make(a.b, l, a.d, a.n, dev)
        for name in a.backends:
            if name == "ref" and l > a.max_ref_length:
                rows.append({"backend": name, "L": l, "skipped": f"L > {a.max_ref_length}"})
                continue
            r = measure(SCANS[name], args, repeats=3 if name == "ref" else 10)
            rows.append({"backend": name, "L": l, **r})
            print(rows[-1], flush=True)
        del args
        torch.cuda.empty_cache()
    try:
        import triton
        tv = triton.__version__
    except ImportError:
        tv = None
    meta = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": tv, "b": a.b, "d": a.d, "n": a.n,
            "dtype": "fp32", "chunk": "default (64) for fast and kernel", "repeats": {"ref": 3, "fast": 10, "kernel": 10},
            "warmup": 1, "timing": "perf_counter around forward+backward with cuda synchronize on both sides",
            "memory": "peak torch.cuda.max_memory_allocated minus bytes allocated by the inputs, reset per case"}
    (out / "bench_scan.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    lines = [f"{meta['gpu']}, triton {tv}, b={a.b}, d={a.d}, n={a.n}, fp32, forward+backward, median [min, max] over repeats", "",
             "| L | backend | time (ms) | peak memory above inputs (MiB) |", "|---|---|---|---|"]
    for r in rows:
        if "oom" in r:
            lines.append(f"| {r['L']} | {r['backend']} | out of memory | - |")
        elif "skipped" in r:
            lines.append(f"| {r['L']} | {r['backend']} | not run ({r['skipped']}) | - |")
        else:
            lines.append(f"| {r['L']} | {r['backend']} | {1e3 * r['median_s']:.2f} [{1e3 * r['min_s']:.2f}, {1e3 * r['max_s']:.2f}] | {r['peak_extra_MiB']:.0f} |")
    (out / "bench_scan.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4))
        for name in a.backends:
            pts = [r for r in rows if r["backend"] == name and "median_s" in r]
            if pts:
                ax[0].loglog([r["L"] for r in pts], [1e3 * r["median_s"] for r in pts], "o-", label=name)
                ax[1].loglog([r["L"] for r in pts], [r["peak_extra_MiB"] for r in pts], "o-", label=name)
        ax[0].set(xlabel="sequence length L", ylabel="forward+backward time (ms)")
        ax[1].set(xlabel="sequence length L", ylabel="peak extra memory (MiB)")
        for x in ax:
            x.legend()
            x.grid(True, which="both", alpha=0.3)
        fig.suptitle(f"{meta['gpu']}: b={a.b}, d={a.d}, n={a.n}, fp32")
        fig.tight_layout()
        fig.savefig(out / "bench_scan.png", dpi=130)
    except ImportError:
        print("matplotlib missing: no plot")


if __name__ == "__main__":
    main()
