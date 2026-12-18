"""Amendment 16: sweep the Triton scan kernel's channels per program (BD) and warps on a GPU, forward plus backward, at the E1 and E5 scan shapes.

    python scripts/tune_kernel.py OUT.json            (GPU only; run by kaggle/job_kt.py)

Inputs as the model passes them under fp16 autocast: x fp16; delta, A, B, C, D fp32 (n = 16). Each configuration is set through MAMBA_KERNEL_BD and MAMBA_KERNEL_WARPS16
(mamba/ssm_triton.py); "default" is the unmodified rule (BD 16, 1 warp at n = 16). Per configuration and shape: 3 warm-up calls, then the median of 30 timed
forward+backward calls (torch.cuda.synchronize around each), and the largest relative difference of y and of every gradient to the default configuration.
candidates() is the rule of Amendment 16, fixed before the sweep: faster means a median at least MARGIN below the default's at that shape.
"""
import json
import math
import os
import statistics
import sys
import time

BDS, WARPS16 = (8, 16, 32, 64), (1, 2, 4, 8)
SHAPES = {"E1": (64, 256, 128, 16), "E5": (32, 512, 512, 16)}     # (b, l, d_inner, n): E1 d_model 64 and E5 d_model 256, expand 2, batch and length of each experiment
MARGIN = 0.05
MAX_CANDIDATES = 3


def candidates(timings):
    """timings: {config: {shape: median seconds}} with a "default" entry -> configs at least MARGIN faster at every shape, best geometric-mean ratio first."""
    base = timings["default"]
    ratios = {c: {s: t[s] / base[s] for s in base} for c, t in timings.items() if c != "default" and all(s in t for s in base)}
    ok = [c for c, r in ratios.items() if all(v <= 1 - MARGIN for v in r.values())]
    return sorted(ok, key=lambda c: (math.prod(ratios[c].values()) ** (1 / len(base)), c))[:MAX_CANDIDATES]


def set_config(cfg):
    for k in ("MAMBA_KERNEL_BD", "MAMBA_KERNEL_WARPS16"):
        os.environ.pop(k, None)
    if cfg != "default":
        bd, w = cfg.split("x")
        os.environ["MAMBA_KERNEL_BD"], os.environ["MAMBA_KERNEL_WARPS16"] = bd, w


def inputs(b, l, d, n):
    import torch
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(b, l, d, device="cuda", generator=g).half()
    delta = torch.exp(torch.empty(b, l, d, device="cuda").uniform_(-6.9, -2.3, generator=g))      # log-uniform in [0.001, 0.1], the init range
    A = -torch.arange(1, n + 1.0, device="cuda").repeat(d, 1)
    B, C = torch.randn(b, l, n, device="cuda", generator=g), torch.randn(b, l, n, device="cuda", generator=g)
    D = torch.randn(d, device="cuda", generator=g)
    gy = torch.randn(b, l, d, device="cuda", generator=g).half()
    return [t.requires_grad_() for t in (x, delta, A, B, C, D)], gy


def fwd_bwd(ins, gy):
    import torch
    from mamba.ssm_triton import selective_scan_triton
    for t in ins:
        t.grad = None
    y, _ = selective_scan_triton(*ins)
    y.backward(gy)
    torch.cuda.synchronize()
    return [y.detach().float()] + [t.grad.float() for t in ins]


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main(out):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    configs = ["default"] + [f"{bd}x{w}" for bd in BDS for w in WARPS16]
    res = {"gpu": torch.cuda.get_device_name(0), "configs": {}, "reference_outputs": "default"}
    ref = {}
    for cfg in configs:
        set_config(cfg)
        rec = {}
        for shape, dims in SHAPES.items():
            ins, gy = inputs(*dims)
            try:
                t0 = time.time()
                outs = fwd_bwd(ins, gy)                       # first call compiles
                rec[f"{shape}_first_call_s"] = round(time.time() - t0, 2)
                for _ in range(3):
                    fwd_bwd(ins, gy)
                ts = []
                for _ in range(30):
                    t = time.perf_counter()
                    fwd_bwd(ins, gy)
                    ts.append(time.perf_counter() - t)
                rec[shape] = statistics.median(ts)
                rec[f"{shape}_min_max"] = [min(ts), max(ts)]
                if cfg == "default":
                    ref[shape] = outs
                rec[f"{shape}_max_rel_diff_to_default"] = max(rel(a, r) for a, r in zip(outs, ref[shape]))
            except Exception as e:                            # e.g. a configuration that does not compile or exceeds shared memory: recorded, not timed
                rec[f"{shape}_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        res["configs"][cfg] = rec
        print(cfg, {k: v for k, v in rec.items() if k in SHAPES or k.endswith("error")}, flush=True)
    set_config("default")
    timings = {c: {s: r[s] for s in SHAPES if s in r} for c, r in res["configs"].items()}
    res["candidates"] = candidates(timings)
    json.dump(res, open(out, "w"), indent=1)
    print("candidates:", res["candidates"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
