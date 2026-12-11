"""Plots for E1 and E2a (and training curves of any run directory).

    .venv\\Scripts\\python.exe scripts\\plot_results.py length  RUNS_DIR OUT.png     E1: accuracy against evaluation length, better lr per model (Amendment 3 a)
    .venv\\Scripts\\python.exe scripts\\plot_results.py curves  RUNS_DIR OUT.png [--metric seq_acc|token_acc|loss] [--chance 0.071]
                                                                                    evaluation metric against training step, one line per run (E2a, precondition runs, pilots)
Intervals are 95% t-intervals over seeds (scripts/stats.py); the dotted line is chance.
"""
import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from analyze_results import CHANCE_E1, acc, better_lr, load_runs
from stats import mean_ci

COLOURS = {"mamba": "#1b6ca8", "transformer": "#c0562b"}


def plot_length(runs_dir, out, title=None, show_all=False):
    runs = load_runs(runs_dir)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    if show_all:                       # thin lines: every seed of every (model, lr) cell
        for (e, model, lr), seeds in sorted(runs.items()):
            if e == "e1" and all(r["lengths"] for r in seeds.values()):
                for sd, r in sorted(seeds.items()):
                    Ls = sorted(int(k) for k in r["lengths"])
                    ax.plot(Ls, [acc(r, L) for L in Ls], lw=0.6, alpha=0.35, color=COLOURS[model], ls="-" if lr < 5e-4 else ":")
    for model in ("mamba", "transformer"):
        lr = better_lr(runs, model)
        if lr is None:
            continue
        seeds = runs[("e1", model, lr)]
        lengths = sorted(int(k) for k in next(iter(seeds.values()))["lengths"])
        stats = [mean_ci([acc(r, L) for r in seeds.values()]) if len(seeds) > 1 else (acc(next(iter(seeds.values())), L), 0.0) for L in lengths]
        mean = [m for m, _ in stats]
        half = [h for _, h in stats]
        ax.errorbar(lengths, mean, yerr=half, marker="o", ms=4, capsize=3, color=COLOURS[model], label=f"{model}, lr {lr:g}, {len(seeds)} seeds")
    ax.axhline(CHANCE_E1, ls=":", c="grey", label="chance (1/15)")
    ax.axvline(256, ls="--", c="lightgrey", lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("evaluation length (trained at 256)")
    ax.set_ylabel("accuracy (>= 1,000 sequences per point)")
    ax.set_title(title or "E1 induction heads: accuracy against length")
    ax.set_ylim(-0.02, 1.02)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot_curves(runs_dir, out, metric="seq_acc", chance=None, title=None, prefix=""):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    n = 0
    for d in sorted(pathlib.Path(runs_dir).iterdir()):
        if not d.name.startswith(prefix):
            continue
        f = d / "metrics.jsonl"
        if not f.exists():
            continue
        rows = [json.loads(l) for l in f.open()]
        pts = [(r["step"], r[f"eval_{metric}"]) for r in rows if f"eval_{metric}" in r]
        if not pts:
            continue
        model = "mamba" if "mamba" in d.name or "pilot" in d.name else "transformer"
        ax.plot(*zip(*pts), marker=".", color=COLOURS[model], alpha=0.8, label=d.name, ls="-" if model == "mamba" else "--")
        n += 1
    if n == 0:
        raise SystemExit(f"no metrics.jsonl with eval_{metric} under {runs_dir}")
    if chance is not None:
        ax.axhline(chance, ls=":", c="grey", label="chance")
    ax.set_xlabel("training step")
    ax.set_ylabel(f"evaluation {metric}")
    ax.set_title(title or f"evaluation {metric} during training")
    ax.legend(fontsize=6, loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["length", "curves"])
    ap.add_argument("runs_dir")
    ap.add_argument("out")
    ap.add_argument("--metric", default="seq_acc")
    ap.add_argument("--chance", type=float, default=None)
    ap.add_argument("--title", default=None)
    ap.add_argument("--prefix", default="", help="curves: only run directories starting with this")
    ap.add_argument("--all", action="store_true", help="length: also draw every seed of every lr as thin lines (solid lr 2e-4, dotted 1e-3)")
    a = ap.parse_args()
    plot_length(a.runs_dir, a.out, a.title, a.all) if a.kind == "length" else plot_curves(a.runs_dir, a.out, a.metric, a.chance, a.title, a.prefix)
    print("wrote", a.out)
