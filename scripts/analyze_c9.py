"""C9 (EXPERIMENTS.md Amendment 14): the pre-registered test of the delta hypothesis, applied as written.

    .venv\\Scripts\\python.exe scripts\\analyze_c9.py RUNS_DIR OUT_PREFIX       (writes OUT_PREFIX.json and OUT_PREFIX.md)

RUNS_DIR holds e3ih_mamba_<arm>_lr0.001_s<seed>/ folders (summary.json, metrics.jsonl, lengths.json; ckpt.pt if present) for arms default and nodelta, seeds 3 to 7.
Health per run (Amendment 4a: loss scale below 1 at any logged point, a stop by train(), non-finite parameters when a checkpoint is present, or no lengths.json = failed).
A seed counts only if both of its runs are healthy. Primary (the only reading of C9): at L=4096, the seed-paired difference default minus nodelta in sequence accuracy with its
95% t-interval (df = n - 1): entirely above 0 -> "for", entirely below 0 -> "against", otherwise "not resolved"; fewer than 3 healthy pairs -> "not assessable".
Secondary, reported and not counted toward C9: the same difference at L = 256, 1024 and 16384. Seeds 0 to 2 (where the hypothesis came from) are refused.
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_health as rh
from stats import mean_ci, paired_diff_ci

NAME = re.compile(r"^e3ih_mamba_(default|nodelta)_lr0\.001_s(\d+)$")
SEEDS = (3, 4, 5, 6, 7)
PRIMARY = "4096"
LENGTHS = ("256", "1024", "4096", "16384")


def load(root):
    runs = {}
    for d in sorted(pathlib.Path(root).iterdir()):
        m = NAME.match(d.name)
        if not m:
            continue
        arm, seed = m.group(1), int(m.group(2))
        if seed not in SEEDS:
            raise SystemExit(f"{d.name}: seed {seed} is not one of the fresh seeds 3 to 7 of Amendment 14")
        if not (d / "summary.json").exists() or not (d / "lengths.json").exists():
            runs.setdefault(arm, {})[seed] = {"failed": True, "reasons": ["no summary.json or lengths.json"]}
            continue
        h = rh.trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
        finite = None
        if (d / "ckpt.pt").exists():
            import torch
            ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
            finite = all(torch.isfinite(v).all().item() for v in ck["model"].values())
        lens = json.loads((d / "lengths.json").read_text())
        runs.setdefault(arm, {})[seed] = {"failed": rh.numerically_failed(finite, h["min_loss_scale"]), "reasons": rh.reasons({**h, "params_all_finite": finite}),
                                          "min_loss_scale": h["min_loss_scale"], "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"],
                                          "seq_acc": {L: lens[L]["seq_acc"] for L in LENGTHS if L in lens}, "n_seq": {L: lens[L]["n_seq"] for L in LENGTHS if L in lens}}
    return runs


def reading(lo, hi):
    return "for" if lo > 0 else "against" if hi < 0 else "not resolved"


def c9(runs):
    dflt, nod = runs.get("default", {}), runs.get("nodelta", {})
    seeds = sorted(s for s in set(dflt) & set(nod) if not dflt[s]["failed"] and not nod[s]["failed"])
    res = {"seeds_used": seeds, "seeds_dropped": sorted(set(SEEDS) - set(seeds)),
           "failed_runs": sorted(f"{a}_s{s}" for a, r in runs.items() for s, v in r.items() if v["failed"])}
    by_len = {}
    for L in LENGTHS:
        a = {s: dflt[s]["seq_acc"][L] for s in seeds if L in dflt[s]["seq_acc"] and L in nod[s]["seq_acc"]}
        b = {s: nod[s]["seq_acc"][L] for s in a}
        row = {"default": a, "nodelta": b}
        if len(a) >= 3:
            mean, half, n = paired_diff_ci(a, b)
            row.update(mean=mean, half_width_95=half, lo=mean - half, hi=mean + half, n=n, reading=reading(mean - half, mean + half),
                       default_mean=mean_ci(list(a.values()))[0], nodelta_mean=mean_ci(list(b.values()))[0])
        else:
            row.update(n=len(a), reading=f"not assessable: only {len(a)} healthy paired seeds")
        by_len[L] = row
    res["by_length"] = by_len
    res["C9"] = {"length": int(PRIMARY), **{k: by_len[PRIMARY].get(k) for k in ("mean", "half_width_95", "lo", "hi", "n", "reading")}}
    return res


def table(res):
    out = ["| L | default seq acc (seeds " + ", ".join(map(str, res["seeds_used"])) + ") | nodelta seq acc | default minus nodelta (95% interval) | reading |", "|---|---|---|---|---|"]
    for L, r in res["by_length"].items():
        f = lambda d: ", ".join(f"{d[s]:.3f}" for s in sorted(d))
        diff = f"{r['mean']:+.3f} +- {r['half_width_95']:.3f}" if "mean" in r else "-"
        out.append(f"| {L}{' (C9)' if L == PRIMARY else ' (secondary)'} | {f(r['default'])} | {f(r['nodelta'])} | {diff} | {r['reading']} |")
    return "\n".join(out) + "\n"


def main(root, prefix):
    runs = load(root)
    res = {**c9(runs), "health": {a: {s: {k: v[k] for k in ("failed", "reasons", "min_loss_scale", "headroom_flag", "max_fp16_fraction") if k in v} for s, v in r.items()} for a, r in runs.items()}}
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1, default=str))
    pathlib.Path(prefix + ".md").write_text(table(res))
    print("C9:", res["C9"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
