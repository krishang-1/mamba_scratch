"""E3 option A (induction heads, Amendment 7c) analysis. Reads runs/<run>/summary.json and metrics.jsonl (+ ckpt.pt if present) of runs named e3ih_mamba_<variant>_lr<lr>_s<seed>.

    .venv\\Scripts\\python.exe scripts\\analyze_e3.py RUNS_DIR OUT_PREFIX

Per variant: sequence and token accuracy per seed, health and fp16 headroom per run, and the seed-paired difference to the default (95% t-interval, df = n - 1) in the wording
of C1: an interval containing 0 is "not resolved". C5 (zoh): "no difference" needs the interval to include 0 AND be narrower than 0.05 in seq_acc; "narrower than 0.05" is
not defined in EXPERIMENTS.md as half-width or full width, so both are printed and the reading is given for each. A variant (or the default) with a numerically failed seed is
"not assessable" (Amendment 4a): the numbers are printed, the paired difference is still computed from what the runs gave, but flagged.
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_health as rh
from stats import paired_diff_ci, verdict

NAME = re.compile(r"^e3ih_mamba_([A-Za-z0-9]+)_lr([0-9.e+-]+)_s(\d+)$")
CRITERION = {"nodelta": "C3", "noB": "C3", "noC": "C3", "allfixed": "C3 (all three; exploratory)", "noconv": "C4", "zoh": "C5", "n1": "exploratory", "n4": "exploratory", "narrow": "exploratory"}


def load(root):
    """{variant: {seed: {"seq", "acc", "failed", "headroom_flag", "max_fp16_fraction"}}}"""
    out = {}
    for d in sorted(pathlib.Path(root).iterdir()):
        m = NAME.match(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        s = json.loads((d / "summary.json").read_text())
        h = rh.trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
        finite = None
        if (d / "ckpt.pt").exists():
            import torch
            ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
            finite = all(torch.isfinite(v).all().item() for v in ck["model"].values())
        out.setdefault(m.group(1), {})[int(m.group(3))] = {
            "seq": s["seq_acc"], "acc": s["token_acc"], "failed": rh.numerically_failed(finite, h["min_loss_scale"]),
            "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"], "min_loss_scale": h["min_loss_scale"]}
    return out


def cell(runs):
    return {"seeds": sorted(runs), "seq_acc": {s: r["seq"] for s, r in runs.items()}, "token_acc": {s: r["acc"] for s, r in runs.items()},
            "failed_seeds": sorted(s for s, r in runs.items() if r["failed"] is True), "headroom_flagged_seeds": sorted(s for s, r in runs.items() if r["headroom_flag"])}


def against_default(variant, runs, default):
    res = {"criterion": CRITERION.get(variant, "?"), **cell(runs[variant])}
    common = sorted(set(runs[variant]) & set(default))
    res["n_paired_seeds"] = len(common)
    nfail = len(res["failed_seeds"]) + len(cell(default)["failed_seeds"])
    res["status"] = ("not assessable: fewer than 3 paired seeds" if len(common) < 3 else
                     f"not assessable: numerical failure in {nfail} runs of this pair of cells (numbers are what the runs gave)" if nfail else "all runs healthy")
    if len(common) >= 2:
        for key, name in (("seq", "seq_acc"), ("acc", "token_acc")):
            mean, half, n = paired_diff_ci({s: runs[variant][s][key] for s in common}, {s: default[s][key] for s in common})
            res[f"paired_{name}"] = {"mean": mean, "half_width_95": half, "full_width": 2 * half, "n": n, "reading": verdict(mean, half)}
        if variant == "zoh":
            d = res["paired_seq_acc"]
            incl0 = abs(d["mean"]) <= d["half_width_95"]
            res["c5"] = {"includes_0": incl0, "no_difference_if_half_width_below_0.05": incl0 and d["half_width_95"] < 0.05, "no_difference_if_full_width_below_0.05": incl0 and d["full_width"] < 0.05}
    return res


def main(root, prefix):
    runs = load(root)
    if "default" not in runs:
        sys.exit("no default runs found")
    res = {"default": cell(runs["default"]), "variants": {v: against_default(v, runs, runs["default"]) for v in sorted(runs) if v != "default"}}
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1, default=str))
    print("default", res["default"]["seq_acc"], "failed", res["default"]["failed_seeds"])
    for v, r in res["variants"].items():
        print(v, r["criterion"], r["status"], r["seq_acc"], r.get("paired_seq_acc"), r.get("c5"))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
