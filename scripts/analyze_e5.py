"""E5 (language-model parity at small scale), criterion C7 of EXPERIMENTS.md, applied as written (Amendment 10).

    .venv\\Scripts\\python.exe scripts\\analyze_e5.py RUNS_DIR [RUNS_DIR ...] OUT.json

Several RUNS_DIRs are read together (Amendment 12: the refined C7 takes one model's runs from the original E5 and the other's from the rerun); a model and seed found twice is an error.
RUNS_DIR holds e5_<model>_lr<lr>_s<seed>/ folders (summary.json, metrics.jsonl; ckpt.pt if present) of the full runs. Final validation loss (nats/token) per run, health per run
(Amendment 4a: loss scale below 1 at any logged point, a stop by train(), or non-finite parameters when a checkpoint is present), and the seed-paired difference Mamba minus transformer
with its 95% t-interval (df = n - 1). C7: "parity" is claimed only if the whole 95% interval lies within +-0.05 nats; an interval that includes 0 but is wider is "not resolved";
an interval that excludes 0 is a resolved difference (whose direction is stated) and is not parity unless it also lies within +-0.05. If any run of a seed failed numerically the
pair count is reduced and the status says so; with fewer than 3 healthy paired seeds the result is "not assessable".
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_health as rh
from stats import paired_diff_ci, verdict

NAME = re.compile(r"^e5_(mamba|transformer)_lr([0-9.e+-]+)_s(\d+)$")
PARITY = 0.05


def load(roots):
    out = {}
    dirs = [d for root in ([roots] if isinstance(roots, (str, pathlib.Path)) else roots) for d in sorted(pathlib.Path(root).iterdir())]
    for d in dirs:
        m = NAME.match(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        if int(m.group(3)) in out.get(m.group(1), {}):
            raise SystemExit(f"{m.group(1)} seed {m.group(3)} found twice (second: {d})")
        s = json.loads((d / "summary.json").read_text())
        h = rh.trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
        finite = None
        if (d / "ckpt.pt").exists():
            import torch
            ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
            finite = all(torch.isfinite(v).all().item() for v in ck["model"].values())
        out.setdefault(m.group(1), {})[int(m.group(3))] = {
            "val_loss": s["loss"], "lr": float(m.group(2)), "failed": rh.numerically_failed(finite, h["min_loss_scale"]), "min_loss_scale": h["min_loss_scale"],
            "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"], "stopped_at_step": h["stopped_at_step"]}
    return out


def c7(runs):
    mam, tra = runs.get("mamba", {}), runs.get("transformer", {})
    seeds = sorted(s for s in set(mam) & set(tra) if not mam[s]["failed"] and not tra[s]["failed"])
    res = {"seeds_used": seeds, "failed_runs": sorted([f"mamba_s{s}" for s, r in mam.items() if r["failed"]] + [f"transformer_s{s}" for s, r in tra.items() if r["failed"]]),
           "val_loss": {m: {s: r["val_loss"] for s, r in runs.get(m, {}).items()} for m in ("mamba", "transformer")}}
    if len(seeds) < 3:
        return {**res, "status": f"not assessable: only {len(seeds)} healthy paired seeds", "reading": None}
    mean, half, n = paired_diff_ci({s: mam[s]["val_loss"] for s in seeds}, {s: tra[s]["val_loss"] for s in seeds})
    lo, hi = mean - half, mean + half
    within = -PARITY <= lo and hi <= PARITY
    res.update(status="all runs healthy" if not res["failed_runs"] else "assessable on the healthy seeds only", paired={"mean": mean, "half_width_95": half, "lo": lo, "hi": hi, "n": n, "reading": verdict(mean, half)},
               parity=within)
    res["reading"] = ("parity (interval within +-0.05 nats)" if within else
                      "not resolved (interval includes 0 and is wider than +-0.05)" if abs(mean) <= half else
                      f"resolved difference, {'Mamba lower' if mean < 0 else 'Mamba higher'} validation loss; not parity (interval not within +-0.05)")
    return res


def main(roots, dest):
    runs = load(roots)
    res = {**c7(runs), "health": {m: {s: {k: r[k] for k in ("failed", "min_loss_scale", "headroom_flag", "max_fp16_fraction", "stopped_at_step")} for s, r in runs[m].items()} for m in runs}}
    pathlib.Path(dest).write_text(json.dumps(res, indent=1, default=str))
    print(res["status"], res["reading"], res.get("paired"))


if __name__ == "__main__":
    main(sys.argv[1:-1], sys.argv[-1])
