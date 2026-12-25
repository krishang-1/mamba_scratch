"""Probes for Amendment 23, run before it is written (timing and determinism only; no result about C6 is read from them).

    .venv\\Scripts\\python.exe scripts\\probe_a23.py OUT_DIR [--dry cpu]

1. Packing. k = 1, 2, 3, 4 concurrent copies (separate processes) of the A23 run configuration (e4z, 16 pairs, lr 3e-3), Mamba copies on
   GPU 0 and transformer copies on GPU 1 at the same time, as A23 would run, 500 steps each. Per run: steps/s from metrics.jsonl between
   the logged steps 100 and 500 (start-up, compilation and the final eval excluded). Sampled every 2 s while they run: utilisation and
   memory of each GPU (nvidia-smi) and the 1-minute load average. Seeds 900 + i: no A23 seed.
2. 64-pair cost: each model alone on its GPU at 64 pairs for 200 steps, steps/s between steps 100 and 200 (timing only).
3. Determinism: A22's seed-1 configuration for 1,000 steps, twice per model (copy A on GPU 0, copy B on GPU 1, both T4); the largest
   absolute difference of the losses logged every 100 steps and of the final evaluation.
Writes OUT_DIR/probe_a23.json. --dry cpu: CPU, the fast scan, 200 steps everywhere, k up to 2 (tests).
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
FULL_STEPS = 90_000                    # A23's run length: runs per hour are counted in full-length runs
MODELS = ("mamba", "transformer")      # GPU 0, GPU 1


def command(model, pairs, seed, steps, out, dry):
    c = [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "e4z", "--model", model, "--pairs", str(pairs), "--lr", "3e-3",
         "--seed", str(seed), "--steps", str(steps), "--out", str(out)]
    return c + (["--device", "cpu", "--scan", "fast"] if dry else [])


def name(model, pairs, seed):
    return f"e4z_{model}_p{pairs}_lr0.003_s{seed}"


def logged(run_dir):
    """{step: (wall_s, loss)} of the training-loss lines."""
    lines = [json.loads(x) for x in open(pathlib.Path(run_dir) / "metrics.jsonl")]
    return {e["step"]: (e["wall_s"], e["loss"]) for e in lines if "loss" in e}


def rate(run_dir, a, b):
    m = logged(run_dir)
    return (b - a) / (m[b][0] - m[a][0])


def gpu_sample():
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10).stdout
        return [dict(zip(("gpu", "util", "mem_used", "mem_total"), map(float, l.split(",")))) for l in q.strip().splitlines()]
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def run_together(jobs, dry):
    """jobs: (model, pairs, seed, steps, out, gpu). Runs them at once; returns (return codes, samples taken every 2 s, seconds)."""
    samples, done = [], threading.Event()

    def watch():
        while not done.wait(2):
            samples.append({"t": round(time.time() - t0, 1), "gpus": gpu_sample(), "load1": os.getloadavg()[0] if hasattr(os, "getloadavg") else None})
    t0 = time.time()
    threading.Thread(target=watch, daemon=True).start()
    logs, ps = [], []
    for m, p, s, n, o, g in jobs:                                    # stderr to a file: a full pipe would block a child (and this loop)
        pathlib.Path(o).mkdir(parents=True, exist_ok=True)
        logs.append(pathlib.Path(o) / f"{name(m, p, s)}.stderr.log")
        ps.append(subprocess.Popen(command(m, p, s, n, o, dry), cwd=ROOT, stdout=subprocess.DEVNULL, stderr=open(logs[-1], "w"),
                                   env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": str(g)}))
    rcs = [(p.wait(), f.read_text()[-800:]) for p, f in zip(ps, logs)]
    done.set()
    return rcs, samples, round(time.time() - t0, 1)


def peaks(samples):
    """Per GPU: the highest utilisation and memory fraction seen; and the highest load average."""
    per = {}
    for s in samples:
        for g in s["gpus"] or []:
            d = per.setdefault(int(g["gpu"]), {"util_max": 0.0, "mem_frac_max": 0.0, "util_mean_sum": 0.0, "n": 0})
            d["util_max"] = max(d["util_max"], g["util"])
            d["mem_frac_max"] = max(d["mem_frac_max"], g["mem_used"] / g["mem_total"])
            d["util_mean_sum"] += g["util"]
            d["n"] += 1
    gpus = {k: {"util_max": v["util_max"], "util_mean": round(v["util_mean_sum"] / v["n"], 1), "mem_frac_max": round(v["mem_frac_max"], 4)} for k, v in per.items()}
    loads = [s["load1"] for s in samples if s["load1"] is not None]
    return {"gpus": gpus, "load1_max": max(loads) if loads else None, "cpu_count": os.cpu_count()}


def pick(packing):
    """The k with the most full-length runs per hour (both GPUs) among those where no run is more than 3x slower than at k = 1 and no
    GPU's memory went above 90%."""
    base = {m: packing["1"]["steps_per_s"][m][0] for m in MODELS}
    ok = {}
    for k, r in packing.items():
        slow = max(base[m] / v for m in MODELS for v in r["steps_per_s"][m])
        mem = max((g["mem_frac_max"] for g in r["peaks"]["gpus"].values()), default=0.0)
        r["max_slowdown"], r["fits"] = round(slow, 3), slow <= 3.0 and mem < 0.9
        if r["fits"]:
            ok[k] = r["runs_per_hour"]
    return max(ok, key=ok.get) if ok else None


def main(out, dry=None):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    steps, ks, hi = (200, (1, 2), 200) if dry else (500, (1, 2, 3, 4), 500)
    res = {"packing": {}, "dry": dry}
    for k in ks:
        d = out / f"pack{k}"
        rcs, samples, sec = run_together([(m, 16, 900 + i, steps, d, g) for g, m in enumerate(MODELS) for i in range(k)], dry)
        sps = {m: [round(rate(d / name(m, 16, 900 + i), 100, hi), 3) for i in range(k)] for m in MODELS}
        res["packing"][str(k)] = {"seconds": sec, "returncodes": [r for r, _ in rcs], "errors": [e for r, e in rcs if r], "steps_per_s": sps,
                                  "runs_per_hour": round(sum(v for m in MODELS for v in sps[m]) * 3600 / FULL_STEPS, 3),
                                  "runs_per_hour_by_model": {m: round(sum(sps[m]) * 3600 / FULL_STEPS, 3) for m in MODELS},
                                  "peaks": peaks(samples), "samples": samples}
    res["picked_k"] = pick(res["packing"])
    d = out / "p64"
    rcs, _, sec = run_together([(m, 64, 900, 200, d, g) for g, m in enumerate(MODELS)], dry)
    res["p64"] = {"seconds": sec, "returncodes": [r for r, _ in rcs], "steps_per_s": {m: round(rate(d / name(m, 64, 900), 100, 200), 3) for m in MODELS}}
    det = {}
    n = 200 if dry else 1000
    for m in MODELS:
        a, b = out / f"det_{m}_A", out / f"det_{m}_B"
        rcs, _, sec = run_together([(m, 16, 1, n, a, 0), (m, 16, 1, n, b, 1)], dry)
        la, lb = logged(a / name(m, 16, 1)), logged(b / name(m, 16, 1))
        sa, sb = (json.loads((x / name(m, 16, 1) / "summary.json").read_text()) for x in (a, b))
        det[m] = {"seconds": sec, "returncodes": [r for r, _ in rcs], "steps_compared": sorted(la),
                  "max_abs_loss_diff": max(abs(la[s][1] - lb[s][1]) for s in la), "identical_losses": all(la[s][1] == lb[s][1] for s in la),
                  "final_eval_diff": {k: abs(sa[k] - sb[k]) for k in ("loss", "token_acc", "seq_acc")}}
    res["determinism"] = det
    (out / "probe_a23.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({"picked_k": res["picked_k"], **{k: {kk: v[kk] for kk in ("runs_per_hour", "max_slowdown", "fits")} for k, v in res["packing"].items()},
                      "p64": res["p64"]["steps_per_s"], "det": {m: (v["identical_losses"], v["max_abs_loss_diff"]) for m, v in det.items()}}), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--dry", choices=["cpu"])
    a = ap.parse_args()
    main(a.out, a.dry)
