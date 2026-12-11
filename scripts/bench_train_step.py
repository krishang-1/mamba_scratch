"""Time optimiser steps (fp16 AMP on CUDA) for presets of the planned experiments. Used to cost them: the output is
measured throughput on this GPU, not a training run.

    .venv\\Scripts\\python.exe scripts\\bench_train_step.py --out runs\\bench_train_step
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mamba import MambaConfig, MambaLM
from mamba.baseline import TransformerLM, match_to_mamba
from mamba.config import TrainConfig
from mamba.train import loss_fn, param_groups

# name: (seq_len, vocab, d_model, n_layer, n_head, batch sizes to try)
PRESETS = {
    "selective_copy_paper": (4096, 16, 64, 2, 2, (64, 16)),
    "induction_heads": (256, 16, 64, 2, 2, (8, 64)),
    "lm_small": (512, 4096, 256, 4, 4, (32,)),
    "selective_copy_L512": (512, 16, 64, 2, 2, (64,)),
    "mqar_L256": (256, 65, 64, 2, 2, (64,)),
    "mqar_L512": (512, 129, 64, 2, 2, (32,)),
}


def time_steps(model, x, y, steps, warmup, amp):
    opt = torch.optim.AdamW(param_groups(model, 0.1), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    def one():
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            logits = model(x)
        loss = loss_fn(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        return loss

    for _ in range(warmup):
        one()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts, loss = [], None
    for _ in range(steps):
        t0 = time.perf_counter()
        loss = one()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    return {"median_s": statistics.median(ts), "min_s": min(ts), "max_s": max(ts), "peak_MiB": torch.cuda.max_memory_allocated() / 2**20,
            "last_loss": float(loss), "finite": bool(torch.isfinite(loss))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/bench_train_step")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--presets", nargs="+", default=list(PRESETS))
    ap.add_argument("--scans", nargs="+", default=["kernel", "fast"])
    a = ap.parse_args()
    rows = []
    for name in a.presets:
        L, V, d, nl, nh, batches = PRESETS[name]
        for bs in batches:
            x = torch.randint(0, V, (bs, L), device="cuda")
            y = torch.randint(0, V, (bs, L), device="cuda")
            variants = [(f"mamba/{s}", lambda s=s: MambaLM(MambaConfig(d_model=d, n_layer=nl, vocab_size=V, scan=s))) for s in a.scans]
            mref = MambaConfig(d_model=d, n_layer=nl, vocab_size=V)
            variants.append(("transformer", lambda: TransformerLM(match_to_mamba(mref, d, nl, nh, tol=0.3))))
            for label, build in variants:
                row = {"preset": name, "model": label, "batch": bs, "seq_len": L, "tokens_per_step": bs * L}
                try:
                    torch.cuda.empty_cache()
                    torch.manual_seed(0)
                    model = build().cuda()
                    row["params"] = model.num_params()
                    r = time_steps(model, x, y, a.steps, 3, amp=True)
                    row.update(r, tokens_per_s=bs * L / r["median_s"])
                except torch.cuda.OutOfMemoryError:
                    row["oom"] = True
                except Exception as e:  # recorded, so one failing variant does not hide the others
                    row["error"] = f"{type(e).__name__}: {e}"[:300]
                rows.append(row)
                print(row, flush=True)
                model = None
                torch.cuda.empty_cache()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "amp": "fp16 autocast + GradScaler", "steps_timed": a.steps}
    (out / "bench_train_step.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    lines = ["| preset | model | batch | step (s) median [min, max] | tokens/s | peak MiB | params |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("oom"):
            lines.append(f"| {r['preset']} | {r['model']} | {r['batch']} | out of memory | - | - | - |")
        elif "error" in r:
            lines.append(f"| {r['preset']} | {r['model']} | {r['batch']} | error: {r['error'][:60]} | - | - | - |")
        else:
            lines.append(f"| {r['preset']} | {r['model']} | {r['batch']} | {r['median_s']:.4f} [{r['min_s']:.4f}, {r['max_s']:.4f}] | {r['tokens_per_s']:.0f} | {r['peak_MiB']:.0f} | {r['params']} |")
    (out / "bench_train_step.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
