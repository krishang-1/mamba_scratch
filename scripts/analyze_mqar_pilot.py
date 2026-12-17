"""Amendment 13 (E4 diagnostic pilot, NOT a test of C6): rank the pilot runs and apply the stopping rule.

    .venv\\Scripts\\python.exe scripts\\analyze_mqar_pilot.py RUNS_DIR OUT_PREFIX       (writes OUT_PREFIX.json and OUT_PREFIX.md)

RUNS_DIR holds e4_<model>_p<pairs>_lr<lr>_s3/ folders (summary.json, metrics.jsonl). Each model's runs are ranked by sequence accuracy (ties: token accuracy over the
query positions); a numerically failed run (Amendment 4a) is ranked last. Rule: if the transformer reaches sequence accuracy >= 0.9 at 4 pairs at any learning rate, a full E4 redo
is to be drafted with each model at the learning rate with the highest sequence accuracy at 4 pairs on its own runs (ties: higher sequence accuracy at 8 pairs, then the lower rate).
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_health as rh

NAME = re.compile(r"^e4_(mamba|transformer)_p(\d+)_lr([0-9.e+-]+)_s3$")
THRESHOLD = 0.9


def load(root):
    runs = []
    for d in sorted(pathlib.Path(root).iterdir()):
        m = NAME.match(d.name)
        if not m:
            continue
        if not (d / "summary.json").exists():
            runs.append({"run": d.name, "model": m.group(1), "pairs": int(m.group(2)), "lr": float(m.group(3)), "failed": True, "seq_acc": None, "token_acc": None})
            continue
        s = json.loads((d / "summary.json").read_text())
        h = rh.trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
        runs.append({"run": d.name, "model": m.group(1), "pairs": int(m.group(2)), "lr": float(m.group(3)), "steps": s["steps"], "seq_acc": s["seq_acc"], "token_acc": s["token_acc"],
                     "failed": rh.numerically_failed(None, h["min_loss_scale"]), "min_loss_scale": h["min_loss_scale"], "headroom_flag": h["headroom_flag"],
                     "max_fp16_fraction": h["max_fp16_fraction"]})
    return runs


def rank(runs):
    return sorted(runs, key=lambda r: (r["failed"], -(r["seq_acc"] or 0.0), -(r["token_acc"] or 0.0)))


def lr_for_redo(runs, model):
    """The lr with the highest sequence accuracy at 4 pairs among healthy runs; ties: higher at 8 pairs, then the lower lr."""
    at = {(r["pairs"], r["lr"]): r["seq_acc"] for r in runs if r["model"] == model and not r["failed"]}
    lrs = sorted({lr for p, lr in at if p == 4})
    if not lrs:
        return None
    return min(lrs, key=lambda lr: (-at[(4, lr)], -at.get((8, lr), -1.0), lr))


def decide(runs):
    t4 = [r for r in runs if r["model"] == "transformer" and r["pairs"] == 4 and not r["failed"]]
    best = max((r["seq_acc"] for r in t4), default=None)
    res = {"transformer_best_seq_acc_at_4_pairs": best, "threshold": THRESHOLD,
           "ranking": {m: [r["run"] for r in rank([r for r in runs if r["model"] == m])] for m in ("transformer", "mamba")},
           "failed_runs": sorted(r["run"] for r in runs if r["failed"])}
    if best is not None and best >= THRESHOLD:
        res.update(decision="draft a full E4 redo (not committed, not run)", redo_lr={m: lr_for_redo(runs, m) for m in ("transformer", "mamba")})
    else:
        res.update(decision="report and stop: the transformer did not reach sequence accuracy 0.9 at 4 pairs", redo_lr=None)
    return res


def table(runs):
    out = ["| model | pairs | lr | sequence accuracy | token accuracy | healthy |", "|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (r["model"] != "transformer", r["pairs"], r["lr"])):
        f = lambda v: "-" if v is None else f"{v:.3f}"
        out.append(f"| {r['model']} | {r['pairs']} | {r['lr']:g} | {f(r['seq_acc'])} | {f(r['token_acc'])} | {'no' if r['failed'] else 'yes'} |")
    return "\n".join(out) + "\n"


def main(root, prefix):
    runs = load(root)
    res = {**decide(runs), "runs": runs}
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1))
    pathlib.Path(prefix + ".md").write_text(table(runs))
    print(res["decision"], res["redo_lr"], "best transformer seq acc at 4 pairs:", res["transformer_best_seq_acc_at_4_pairs"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
