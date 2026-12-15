"""E4 (MQAR-style task) analysis, draft Amendment 6 (NOT in force until approved). Reads runs/<run>/summary.json and metrics.jsonl (+ ckpt.pt) of runs named
e4_<model>_p<pairs>_lr<lr>_s<seed>.

    .venv\\Scripts\\python.exe scripts\\analyze_e4.py RUNS_DIR OUT_PREFIX

Accuracy = token accuracy over the query positions (final evaluation, 1,024 sequences). d(s, p) = Mamba - transformer for seed s and p pairs.
C6 (Amendment 6b): the seed-paired quantity d(s, 4) - d(s, 32) has a 95% t-interval (df = 2) entirely above 0 -> supported; entirely below 0 -> against; else not resolved;
and only if all 3 seeds of both models pass the health rule at p = 4 and p = 32 (otherwise "not assessable: numerical failure in k of n seeds", with the literal output).
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_health as rh
from stats import mean_ci, paired_diff_ci, verdict

NAME = re.compile(r"^e4_(mamba|transformer)_p(\d+)_lr([0-9.e+-]+)_s(\d+)$")
PAIRS = (4, 8, 16, 32)


def load(root):
    """{(model, pairs): {seed: {"acc": token_acc, "seq": seq_acc, "failed": bool or None}}}"""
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
        out.setdefault((m.group(1), int(m.group(2))), {})[int(m.group(4))] = {
            "acc": s["token_acc"], "seq": s["seq_acc"], "failed": rh.numerically_failed(finite, h["min_loss_scale"]),
            "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"]}
    return out


def c6(runs):
    seeds = lambda m, p: runs.get((m, p), {})
    cells = [(m, p) for m in ("mamba", "transformer") for p in (4, 32)]
    n = sum(len(seeds(*c)) for c in cells)
    nfail = sum(r["failed"] is True for c in cells for r in seeds(*c).values())
    common = set.intersection(*(set(seeds(*c)) for c in cells)) if all(seeds(*c) for c in cells) else set()
    if len(common) < 2:
        return {"literal": "not assessable: fewer than 2 seeds with all four cells", "reading": "not assessable: fewer than 2 seeds with all four cells"}
    d = lambda s, p: seeds("mamba", p)[s]["acc"] - seeds("transformer", p)[s]["acc"]
    slope = {s: d(s, 4) - d(s, 32) for s in common}
    mean, half, k = paired_diff_ci(slope, {s: 0.0 for s in common})
    literal = "supported" if mean - half > 0 else "against" if mean + half < 0 else "not resolved"
    reading = literal if (nfail == 0 and len(common) == 3) else f"not assessable: numerical failure in {nfail} of {n} runs of the four cells (or fewer than 3 seeds); literal output: {literal}"
    return {"d4_minus_d32_mean": mean, "half_width_95": half, "n_seeds": k, "literal": literal, "reading": reading}


def main(root, prefix):
    runs = load(root)
    res = {"cells": {f"{m}/p{p}": r for (m, p), r in sorted(runs.items())}, "C6": c6(runs)}
    for p in PAIRS:
        if all(runs.get((m, p)) for m in ("mamba", "transformer")):
            mean, half, n = paired_diff_ci({s: r["acc"] for s, r in runs[("mamba", p)].items()}, {s: r["acc"] for s, r in runs[("transformer", p)].items()})
            res.setdefault("exploratory_d_by_pairs", {})[p] = {"mean": mean, "half_width_95": half, "n": n, "reading": verdict(mean, half)}
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res["C6"], indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
