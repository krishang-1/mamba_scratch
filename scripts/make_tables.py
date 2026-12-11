"""Markdown tables for E1 and E2a from the run directories (same rules as analyze_results.py).
    .venv\\Scripts\\python.exe scripts\\make_tables.py results\\e1_e2a_runs results\\e1_e2a_tables.md results\\e1_e2a_health.json
The health file (scripts\\run_health.py) adds a per-run numerical-health table and a statement of what the failures mean for C1 and C2."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from analyze_results import acc, better_lr, e2a_tables, load_runs
from stats import mean_ci, paired_diff_ci, verdict

runs = load_runs(sys.argv[1])
L = [256, 512, 1024, 2048, 4096, 8192, 16384]
health = json.loads(pathlib.Path(sys.argv[3]).read_text())
mamba = {k: v for k, v in health.items() if "_mamba_" in k}
nfail = sum(v["numerically_failed"] for v in mamba.values())
out = ["# E1 and E2a tables (3 seeds; 95% t-intervals, df = 2, factor 4.303; an interval can extend outside [0, 1], it is not a probability interval)\n"]
out.append(f"**Numerical health comes first: {nfail} of {len(mamba)} Mamba runs failed numerically** (rule in `scripts/run_health.py`: non-finite parameters at the end, or the fp16 loss scale below 1 at any logged point). "
           "The verdicts below are the literal outputs of the criteria (C1 against, C2 not resolved). Runs that failed numerically do not test C1 or C2, "
           "because what they measure is the failure, not the model's ability; no transformer run failed. The cause is under diagnosis (REPORT section 7.1).\n")
out.append("## Numerical health per run\n")
out.append("| run | numerically failed | why | min loss scale | first logged step with scale < 1 | final eval seq acc |")
out.append("|---|---|---|---|---|---|")
for k, v in health.items():
    out.append(f"| {k} | {'**yes**' if v['numerically_failed'] else 'no'} | {'; '.join(v['failure_reasons']) or '-'} | {v['min_loss_scale']:.2g} | {v['first_step_scale_below_1'] or '-'} | {v['final_eval_seq_acc']:.3f} |")
out.append("")
out.append("## E1 accuracy by evaluation length, mean +- half-width (per-seed values 0 / 1 / 2 below each mean)\n")
out.append("| model, lr | " + " | ".join(f"L={x}" for x in L) + " |")
out.append("|---|" + "---|" * len(L))
for (e, m, lr), seeds in sorted(runs.items()):
    if e != "e1":
        continue
    mark = " (better lr)" if lr == better_lr(runs, m) else ""
    cells, per = [], []
    for x in L:
        v = [acc(seeds[s], x) for s in sorted(seeds)]
        mean, half = mean_ci(v)
        cells.append(f"{mean:.3f} +- {half:.3f}")
        per.append(" / ".join(f"{a:.3f}" for a in v))
    out.append(f"| {m}, {lr:g}{mark} | " + " | ".join(cells) + " |")
    out.append("| per seed | " + " | ".join(per) + " |")
lm, lt = better_lr(runs, "mamba"), better_lr(runs, "transformer")
out.append(f"\n## E1 seed-paired difference, Mamba (lr {lm:g}) minus transformer (lr {lt:g}), accuracy\n")
out.append("| L | mean difference | +- half-width | reading |")
out.append("|---|---|---|---|")
for x in L:
    a = {s: acc(r, x) for s, r in runs[("e1", "mamba", lm)].items()}
    b = {s: acc(r, x) for s, r in runs[("e1", "transformer", lt)].items()}
    m, h, n = paired_diff_ci(a, b)
    out.append(f"| {x} | {m:+.3f} | {h:.3f} | {verdict(m, h)} |")
e = e2a_tables(runs)
out.append("\n## E2a selective copying L=512, 40,000 steps, sequence accuracy on 1,024 sequences (lr 1e-3)\n")
out.append("| model | seed 0 | seed 1 | seed 2 | mean +- half-width |")
out.append("|---|---|---|---|---|")
for m in ("mamba", "transformer"):
    v = e[m]["seq_acc_by_seed"]
    out.append(f"| {m} | " + " | ".join(f"{v[s]:.3f}" for s in sorted(v)) + f" | {e[m]['seq_acc_mean']:.3f} +- {e[m]['seq_acc_half_width_95']:.3f} |")
p = e["exploratory_paired_mamba_minus_transformer"]
out.append("\nMamba runs in these tables that failed numerically: " + ", ".join(k for k, v in mamba.items() if v["numerically_failed"]) + ".")
out.append(f"\nExploratory paired difference (Mamba minus transformer): {p['mean']:+.3f} +- {p['half_width_95']:.3f}, {p['reading']}.")
pathlib.Path(sys.argv[2]).write_text("\n".join(out) + "\n")
print("\n".join(out))
