"""Exploratory length evaluation of Job M's checkpoints (EXPERIMENTS.md Amendment 11). NOT a test of C3, C4 or C5: decided after the L=256 ceiling was seen.

    .venv\\Scripts\\python.exe scripts\\analyze_len.py job_len_results.json OUT_PREFIX

For each evaluation length and variant: sequence accuracy per seed, the mean, and the seed-paired difference to the default with its 95% t-interval (df = n - 1) in the wording of
C1 ("not resolved" when the interval includes 0). Models with non-finite parameters or loss at any length are listed apart and excluded from the differences. Writes OUT_PREFIX.json and OUT_PREFIX.md.
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from stats import mean_ci, paired_diff_ci, verdict

NAME = re.compile(r"^e3ih_mamba_([A-Za-z0-9]+)_lr[0-9.e+-]+_s(\d+)$")


def tables(res):
    """{length: {variant: {seed: acc}}}, the models excluded for non-finite values, and the models not evaluated."""
    by, bad, skipped = {}, [], []
    for name, m in res["models"].items():
        v, s = NAME.match(name).groups()
        if "skipped" in m:
            skipped.append(name)
        elif m["nonfinite_loss"] or not m["params_finite"]:
            bad.append(name)
        else:
            for L, a in m["seq_acc"].items():
                by.setdefault(int(L), {}).setdefault(v, {})[int(s)] = a
    return by, bad, skipped


def analyse(res):
    by, bad, skipped = tables(res)
    out = {"excluded_nonfinite": bad, "not_evaluated": skipped, "by_length": {}}
    for L in sorted(by):
        cells = by[L]
        d = cells.get("default", {})
        out["by_length"][L] = {}
        for v in sorted(cells):
            row = {"seq_acc": cells[v], "mean": sum(cells[v].values()) / len(cells[v])}
            if v != "default" and len(set(cells[v]) & set(d)) >= 2:
                m, h, n = paired_diff_ci(cells[v], d)
                row["paired_vs_default"] = {"mean": m, "half_width_95": h, "n": n, "reading": verdict(m, h)}
            out["by_length"][L][v] = row
    return out


def markdown(out):
    lines = ["# Length evaluation of Job M checkpoints (exploratory, Amendment 11; cannot settle C3, C4, C5)\n"]
    for L, cells in out["by_length"].items():
        lines += [f"\n## L = {L}\n", "| variant | seq acc seeds 0, 1, 2 | mean | difference to default (95% interval) |", "|---|---|---|---|"]
        for v, r in cells.items():
            p = r.get("paired_vs_default")
            lines.append(f"| {v} | {', '.join(f'{r['seq_acc'][s]:.3f}' for s in sorted(r['seq_acc']))} | {r['mean']:.3f} | "
                         + (f"{p['mean']:+.3f} +- {p['half_width_95']:.3f}: {p['reading']}" if p else "-") + " |")
    return "\n".join(lines) + "\n"


def main(path, prefix):
    out = analyse(json.load(open(path)))
    pathlib.Path(prefix + ".json").write_text(json.dumps(out, indent=1))
    pathlib.Path(prefix + ".md").write_text(markdown(out), encoding="utf-8")
    print(markdown(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
