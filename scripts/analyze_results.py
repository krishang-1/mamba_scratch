"""Tables and claim verdicts for E1 and E2a, applying EXPERIMENTS.md Amendment 3 exactly as written.

    .venv\\Scripts\\python.exe scripts\\analyze_results.py runs\\kaggle_i\\runs --out results\\e1_e2a_analysis.json

Reads <runs>/<exp>_<model>_lr<lr>_s<seed>/{summary.json,lengths.json}. Mean and 95% t-interval over seeds (df = n-1), paired differences by seed (scripts/stats.py).
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from stats import mean_ci, paired_diff_ci, verdict

NAME = re.compile(r"^(e1|e2a)_(mamba|transformer)_lr([0-9.e+-]+)_s(\d+)$")
CHANCE_E1 = 1 / 15                      # induction heads, vocab 16: 15 ordinary tokens


def load_runs(root) -> dict:
    """{(exp, model, lr): {seed: {"summary": ..., "lengths": ... or None}}}"""
    runs = {}
    for d in sorted(pathlib.Path(root).iterdir()):
        m = NAME.match(d.name)
        if not m or not (d / "summary.json").exists():
            continue
        exp, model, lr, seed = m.group(1), m.group(2), float(m.group(3)), int(m.group(4))
        lengths = json.loads((d / "lengths.json").read_text()) if (d / "lengths.json").exists() else None
        runs.setdefault((exp, model, lr), {})[seed] = {"summary": json.loads((d / "summary.json").read_text()), "lengths": lengths}
    return runs


def acc(run, length):
    return run["lengths"][str(length)]["seq_acc"]


def better_lr(runs, model):
    """Amendment 3 a: the lr with the higher mean accuracy at L=256 over seeds; if the means differ by less than 0.01, the lower mean loss at L=256."""
    cells = {lr: s for (e, m, lr), s in runs.items() if e == "e1" and m == model}
    if not cells:
        return None
    mean = {lr: sum(acc(r, 256) for r in s.values()) / len(s) for lr, s in cells.items()}
    loss = {lr: sum(r["lengths"]["256"]["loss"] for r in s.values()) / len(s) for lr, s in cells.items()}
    best = max(mean, key=mean.get)
    close = [lr for lr in cells if mean[best] - mean[lr] < 0.01]
    return min(close, key=lambda lr: loss[lr]) if len(close) > 1 else best


def e1_tables(runs):
    out = {}
    for (e, m, lr), seeds in sorted(runs.items()):
        if e != "e1" or any(r["lengths"] is None for r in seeds.values()):
            continue
        lengths = sorted(int(k) for k in next(iter(seeds.values()))["lengths"])
        row = {}
        for L in lengths:
            vals = [acc(r, L) for r in seeds.values()]
            mean, half = mean_ci(vals) if len(vals) > 1 else (vals[0], float("nan"))
            row[L] = {"mean": mean, "half_width_95": half, "per_seed": {s: acc(r, L) for s, r in sorted(seeds.items())}}
        out[f"{m}@lr{lr:g}"] = {"n_seeds": len(seeds), "by_length": row}
    return out


def c1_verdict(runs, length=4096):
    lr_m, lr_t = better_lr(runs, "mamba"), better_lr(runs, "transformer")
    if lr_m is None or lr_t is None:
        return {"verdict": "not assessable: a model has no E1 runs"}
    M, T = runs[("e1", "mamba", lr_m)], runs[("e1", "transformer", lr_t)]
    m_vals = {s: acc(r, length) for s, r in M.items()}
    t_vals = {s: acc(r, length) for s, r in T.items()}
    res = {"mamba_lr": lr_m, "transformer_lr": lr_t, "length": length, "mamba_acc_by_seed": m_vals, "transformer_acc_by_seed": t_vals,
           "mamba_seeds": len(M), "transformer_seeds": len(T)}
    if len(set(M) & set(T)) < 2:
        return {**res, "verdict": "not assessable: fewer than 2 paired seeds"}
    mean, half, n = paired_diff_ci(m_vals, t_vals)
    res.update(paired_mean=mean, paired_half_width_95=half, paired_n=n, paired_reading=verdict(mean, half))
    res["transformer_solves_L256_in_every_seed"] = all(acc(r, 256) >= 0.9 for r in T.values())
    res["mamba_solves_L256_in_every_seed"] = all(acc(r, 256) >= 0.9 for r in M.values())
    if all(acc(r, 256) <= 0.15 for r in list(M.values()) + list(T.values())):
        res["verdict"] = "not assessable: both models failed at L=256 (step count too small, not a finding)"
    elif any(v < 0.9 for v in m_vals.values()) or mean + half < 0:
        res["verdict"] = "against"
    elif all(v >= 0.9 for v in m_vals.values()) and mean - half > 0:
        res["verdict"] = "supported"
    else:
        res["verdict"] = "not resolved"
    return res


def e2a_tables(runs):
    out = {}
    for (e, m, lr), seeds in sorted(runs.items()):
        if e != "e2a":
            continue
        sa = {s: r["summary"]["seq_acc"] for s, r in seeds.items()}
        ta = {s: r["summary"]["token_acc"] for s, r in seeds.items()}
        mean, half = mean_ci(list(sa.values())) if len(sa) > 1 else (list(sa.values())[0], float("nan"))
        out[m] = {"lr": lr, "n_seeds": len(sa), "seq_acc_by_seed": sa, "token_acc_by_seed": ta, "seq_acc_mean": mean, "seq_acc_half_width_95": half,
                  "eval_sequences": next(iter(seeds.values()))["summary"]["eval_sequences"]}
    if "mamba" in out and "transformer" in out and len(set(out["mamba"]["seq_acc_by_seed"]) & set(out["transformer"]["seq_acc_by_seed"])) >= 2:
        mean, half, n = paired_diff_ci(out["mamba"]["seq_acc_by_seed"], out["transformer"]["seq_acc_by_seed"])
        out["exploratory_paired_mamba_minus_transformer"] = {"mean": mean, "half_width_95": half, "n": n, "reading": verdict(mean, half)}
    return out


def c2_outcome(e2a):
    """Amendment 3 b: only C2's first condition can be evaluated from E2a."""
    if "mamba" not in e2a:
        return "not assessable: no E2a Mamba runs"
    sa = e2a["mamba"]["seq_acc_by_seed"]
    if len(sa) < 3:
        return f"incomplete: {len(sa)} of 3 seeds"
    if all(v >= 0.9 for v in sa.values()):
        return "necessary condition of C2 met (default Mamba sequence accuracy >= 0.9 in all 3 seeds); C2 itself not assessed until the all-fixed arm (E3) is run"
    return "not resolved at this budget (default Mamba below 0.9 sequence accuracy in at least one seed)"


def main(root, dest):
    runs = load_runs(root)
    e1, e2a = e1_tables(runs), e2a_tables(runs)
    res = {"runs_found": {f"{e}/{m}/lr{lr:g}": sorted(s) for (e, m, lr), s in sorted(runs.items())},
           "e1_tables": e1, "better_lr": {m: better_lr(runs, m) for m in ("mamba", "transformer")}, "C1": c1_verdict(runs),
           "e2a": e2a, "C2": c2_outcome(e2a)}
    pathlib.Path(dest).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: res[k] for k in ("runs_found", "better_lr", "C1", "C2")}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "analysis.json")
