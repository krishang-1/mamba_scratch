"""E1 accuracy against evaluation length for the Amendment 4 rerun: both learning rates of both models, every seed shown.

    .venv\\Scripts\\python.exe scripts\\plot_rerun.py RERUN_RUNS_DIR JOB_I_RUNS_DIR OUT.png

Mamba from the rerun (B14 fix), transformer from Job I (Amendment 4b). Lines are the mean of 3 seeds, dots the seeds. Colours follow the categorical order of the
dataviz palette (validated for 4 adjacent slots: all checks pass, contrast below 3:1 for three slots, hence direct labels and the table in results/e1_e2a_rerun_tables.md);
the transformer is dashed with open markers, the second encoding that does not depend on colour. Dotted: chance (1/15); light dashed: the 0.9 bar of C1.
"""
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from analyze_results import CHANCE_E1, acc, load_runs

L = [256, 512, 1024, 2048, 4096, 8192, 16384]
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
# (model, lr) -> (label, colour, linestyle, marker, marker face)
CELLS = {("mamba", 0.001): ("Mamba lr 1e-3 (rule's choice)", "#257de0", "-", "o", "#257de0"),
         ("mamba", 0.0002): ("Mamba lr 2e-4", "#f47230", "-", "s", "#f47230"),
         ("transformer", 0.0002): ("transformer lr 2e-4", "#00b894", "--", "o", "white"),
         ("transformer", 0.001): ("transformer lr 1e-3", "#f2a600", "--", "s", "white")}


def main(rerun, job1, out):
    runs = {**{k: v for k, v in load_runs(rerun).items() if k[1] == "mamba"}, **{k: v for k, v in load_runs(job1).items() if k[1] == "transformer"}}
    fig, ax = plt.subplots(figsize=(7.2, 5.0), dpi=160)
    ax.set_xscale("log", base=2)
    for (e, m, lr), seeds in sorted(runs.items()):
        if e != "e1":
            continue
        label, colour, ls, marker, face = CELLS[(m, lr)]
        vals = {x: [acc(seeds[s], x) for s in sorted(seeds)] for x in L}
        mean = [sum(vals[x]) / len(vals[x]) for x in L]
        for x in L:
            ax.scatter([x] * len(vals[x]), vals[x], s=14, color=colour, alpha=0.45, linewidths=0, zorder=2)
        ax.plot(L, mean, ls, color=colour, lw=2, marker=marker, ms=6, mfc=face, mec=colour, mew=1.5, label=label, zorder=3)
    ax.axhline(CHANCE_E1, color=MUTED, lw=1, ls=":", zorder=1)
    ax.text(256, CHANCE_E1 + 0.012, "chance (1/15)", color=MUTED, fontsize=8, va="bottom")
    ax.axhline(0.9, color=GRID, lw=1.2, ls=(0, (6, 3)), zorder=1)
    ax.text(16384, 0.9 + 0.012, "0.9 (the bar of C1)", color=MUTED, fontsize=8, ha="right", va="bottom")
    ax.set_xticks(L)
    ax.set_xticklabels([str(x) for x in L], color=INK, fontsize=9)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("evaluation length (trained at 256; log scale)", color=INK, fontsize=9)
    ax.set_ylabel("accuracy (1,024 sequences per point)", color=INK, fontsize=9)
    ax.tick_params(colors=INK, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color("#999999")
    ax.set_title("Induction heads: accuracy against evaluation length", loc="left", color=INK, fontsize=11, fontweight="bold", pad=22)
    ax.text(0, 1.03, "3 seeds per line (dots = seeds), 50,000 steps at L=256. Mamba: rerun with the B14 fix. Transformer: Job I, batch 64.", transform=ax.transAxes,
            color=MUTED, fontsize=8, va="bottom")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
