"""Apply the E5 learning-rate rule (EXPERIMENTS.md Amendments 5b and 8b) to pilot runs.

    .venv\\Scripts\\python.exe scripts\\pick_e5_lr.py OUT.json PILOT_DIR [PILOT_DIR ...]

PILOT_DIR holds e5_<model>_lr<lr>_s0/ folders with summary.json and metrics.jsonl (the pilots of Jobs e5p and e5q together). Per model: among runs that pass the health rule
(Amendment 4a: loss scale below 1 at any logged point, or a stop by train(); parameters are not available without checkpoints and are reported as unknown), the lr with the lowest final
validation loss; losses within 0.01 nats of the best count as tied and the LOWER lr wins; a failed lr is ineligible and listed; if the pick is the smallest or the largest lr of the
grid the optimum is "not bracketed" and E5 is not started.
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_health as rh

NAME = re.compile(r"^e5_(mamba|transformer)_lr([0-9.e+-]+)_s0$")
TIE = 0.01


def load(dirs):
    runs = {}
    for root in dirs:
        for d in sorted(pathlib.Path(root).iterdir()):
            m = NAME.match(d.name)
            if not m or not (d / "summary.json").exists():
                continue
            s = json.loads((d / "summary.json").read_text())
            h = rh.trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
            runs.setdefault(m.group(1), {})[float(m.group(2))] = {"val_loss": s["loss"], "failed": rh.numerically_failed(None, h["min_loss_scale"]),
                                                                  "min_loss_scale": h["min_loss_scale"], "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"]}
    return runs


def pick(cells):
    """cells: {lr: {"val_loss", "failed"}} -> result dict for one model."""
    grid = sorted(cells)
    ok = {lr: c for lr, c in cells.items() if not c["failed"]}
    res = {"grid": grid, "failed_lrs": sorted(lr for lr, c in cells.items() if c["failed"])}
    if not ok:
        return {**res, "lr": None, "status": "no eligible lr: E5 not started"}
    best = min(c["val_loss"] for c in ok.values())
    lr = min(lr for lr, c in ok.items() if c["val_loss"] <= best + TIE)
    res.update(lr=lr, best_val_loss=best, val_loss_of_pick=ok[lr]["val_loss"])
    res["status"] = "optimum not bracketed (edge of the grid): E5 not started" if lr in (grid[0], grid[-1]) else "bracketed"
    return res


def main(out, dirs):
    runs = load(dirs)
    res = {m: {**pick(runs[m]), "val_loss_by_lr": {str(lr): c["val_loss"] for lr, c in sorted(runs[m].items())},
               "headroom_flag_lrs": sorted(lr for lr, c in runs[m].items() if c["headroom_flag"])} for m in sorted(runs)}
    pathlib.Path(out).write_text(json.dumps(res, indent=1))
    for m, r in res.items():
        print(m, r["status"], "lr", r["lr"], r["val_loss_by_lr"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
