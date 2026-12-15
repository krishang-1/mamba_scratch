"""E4 (MQAR-style task) analysis, EXPERIMENTS.md Amendment 6. Reads runs/<run>/summary.json and metrics.jsonl (+ ckpt.pt) of runs named e4_<model>_p<pairs>_lr<lr>_s<seed>.

    .venv\\Scripts\\python.exe scripts\\analyze_e4.py RUNS_DIR OUT_PREFIX

Per pair count: both accuracies (token accuracy over the query positions, and sequence accuracy) per seed for both models, health and fp16 headroom per run, and the
seed-paired difference Mamba minus transformer with its 95% t-interval (df = n - 1) in the wording of C1's paired part. A cell with a numerically failed seed is
"not assessable: numerical failure in k of n seeds" (Amendment 4a), with the numbers it would have given. NO composite verdict for C6 is computed (Amendment 6b).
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


def per_pairs(runs, p):
    """Both models' accuracies and the paired differences at one pair count, with the health gate."""
    out = {}
    for m in ("mamba", "transformer"):
        cell = runs.get((m, p), {})
        out[m] = {"seeds": sorted(cell), "token_acc": {s: r["acc"] for s, r in cell.items()}, "seq_acc": {s: r["seq"] for s, r in cell.items()},
                  "failed_seeds": sorted(s for s, r in cell.items() if r["failed"] is True), "headroom_flagged_seeds": sorted(s for s, r in cell.items() if r["headroom_flag"])}
    nfail = len(out["mamba"]["failed_seeds"]) + len(out["transformer"]["failed_seeds"])
    n = len(out["mamba"]["seeds"]) + len(out["transformer"]["seeds"])
    common = sorted(set(out["mamba"]["seeds"]) & set(out["transformer"]["seeds"]))
    res = {**out, "n_paired_seeds": len(common)}
    if len(common) >= 2:
        for key, name in (("acc", "token_acc"), ("seq", "seq_acc")):
            mean, half, k = paired_diff_ci({s: runs[("mamba", p)][s][key] for s in common}, {s: runs[("transformer", p)][s][key] for s in common})
            res[f"paired_{name}"] = {"mean": mean, "half_width_95": half, "n": k, "reading": verdict(mean, half)}
    if len(common) < 3:
        res["status"] = f"not assessable: only {len(common)} paired seeds ran"
    elif nfail:
        res["status"] = f"not assessable: numerical failure in {nfail} of {n} runs of this pair count (numbers above are what the runs gave)"
    else:
        res["status"] = "all runs healthy"
    return res


def main(root, prefix):
    runs = load(root)
    res = {"by_pairs": {p: per_pairs(runs, p) for p in PAIRS if any(m_p[1] == p for m_p in runs)}}
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1, default=str))
    for p, r in res["by_pairs"].items():
        print(p, r["status"], {k: r.get(k) for k in ("paired_token_acc", "paired_seq_acc")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
