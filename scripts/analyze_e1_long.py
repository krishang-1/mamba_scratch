"""Amendment 15 (exploratory, cannot change C1): E1 Mamba at 150,000 steps against the 50,000-step runs of Job J, same lr (1e-3) and seeds 0 to 2.

    .venv\\Scripts\\python.exe scripts\\analyze_e1_long.py LONG_RUNS_DIR JOBJ_RUNS_DIR OUT_PREFIX     (writes OUT_PREFIX.json and OUT_PREFIX.md)

Per seed: health (Amendment 4a: loss scale below 1 at any logged point, a stop by train(); a run without lengths.json is failed) and sequence accuracy by length.
The question of Amendment 15: does every seed reach sequence accuracy >= 0.9 at L=4096 after 150,000 steps ("yes" only if all three runs are healthy and at or above 0.9).
Also reported, exploratory: the seed-paired difference 150,000 minus 50,000 steps at every length with its 95% t-interval (df = 2).
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_health as rh
from stats import paired_diff_ci, verdict

NAME = re.compile(r"^e1_mamba_lr0\.001_s([012])$")
SEEDS = (0, 1, 2)
THRESHOLD, LENGTH = 0.9, "4096"


def load(root, steps):
    out = {}
    for d in sorted(pathlib.Path(root).iterdir()):
        m = NAME.match(d.name)
        if not m:
            continue
        seed = int(m.group(1))
        if not (d / "summary.json").exists() or not (d / "lengths.json").exists():
            out[seed] = {"failed": True, "reasons": ["no summary.json or lengths.json"], "seq_acc": {}}
            continue
        s = json.loads((d / "summary.json").read_text())
        if s["steps"] != steps:
            raise SystemExit(f"{d}: {s['steps']} steps, expected {steps}")
        h = rh.trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
        out[seed] = {"failed": rh.numerically_failed(None, h["min_loss_scale"]), "min_loss_scale": h["min_loss_scale"], "headroom_flag": h["headroom_flag"],
                     "seq_acc": {L: v["seq_acc"] for L, v in json.loads((d / "lengths.json").read_text()).items()}}
    return out


def analyse(long, short):
    healthy = [s for s in SEEDS if s in long and not long[s]["failed"]]
    at = {s: long[s]["seq_acc"].get(LENGTH) for s in healthy}
    res = {"seeds_healthy": healthy, "failed_seeds": sorted(s for s in long if long[s]["failed"]), "seq_acc_4096": at,
           "all_seeds_at_least_0.9_at_4096": "yes" if len(healthy) == 3 and all(v is not None and v >= THRESHOLD for v in at.values()) else "no"}
    if len(healthy) < 3:
        res["note"] = "not every seed is healthy, so the answer is 'no' by the rule, whatever the accuracies"
    diffs = {}
    for L in sorted({L for s in healthy for L in long[s]["seq_acc"]}, key=int):
        a = {s: long[s]["seq_acc"][L] for s in healthy if L in long[s]["seq_acc"] and s in short and not short[s]["failed"] and L in short[s]["seq_acc"]}
        b = {s: short[s]["seq_acc"][L] for s in a}
        if len(a) >= 2:
            m, h, n = paired_diff_ci(a, b)
            diffs[L] = {"long": a, "short": b, "mean": m, "half_width_95": h, "n": n, "reading": verdict(m, h)}
    res["long_minus_short"] = diffs
    return res


def table(res):
    out = ["| L | 150,000 steps (seeds 0, 1, 2) | 50,000 steps (Job J) | 150k minus 50k (95% interval) |", "|---|---|---|---|"]
    for L, r in res["long_minus_short"].items():
        f = lambda d: ", ".join(f"{d[s]:.3f}" for s in sorted(d))
        out.append(f"| {L} | {f(r['long'])} | {f(r['short'])} | {r['mean']:+.3f} +- {r['half_width_95']:.3f}: {r['reading']} |")
    return "\n".join(out) + f"\n\nAll seeds at sequence accuracy >= 0.9 at L=4096 after 150,000 steps: **{res['all_seeds_at_least_0.9_at_4096']}**\n"


def main(long_root, short_root, prefix):
    res = analyse(load(long_root, 150_000), load(short_root, 50_000))
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1))
    pathlib.Path(prefix + ".md").write_text(table(res))
    print(res["all_seeds_at_least_0.9_at_4096"], res["seq_acc_4096"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
