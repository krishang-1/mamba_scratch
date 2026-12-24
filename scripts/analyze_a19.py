"""Amendment 19 (MQAR at 16 pairs, Zoology format; an exploratory pilot, NOT a test of C6): the rule of 19b and the table.

    .venv\\Scripts\\python.exe scripts\\analyze_a19.py RUNS_DIR RECORD_JSON OUT_PREFIX        (writes OUT_PREFIX.json and OUT_PREFIX.md)

RUNS_DIR holds e4z_<model>_p16_lr<lr>_s0/ folders (summary.json, metrics.jsonl); RECORD_JSON is scripts/run_a19.py's record, whose per-run health
(Amendment 4a, with the checkpoint's parameter check) is used when present; otherwise the loss-scale part of the rule is applied to metrics.jsonl.
Rule: learnable = sequence accuracy >= 0.9 on a healthy transformer run at some learning rate. If so, the Mamba run uses the best learnable rate
(highest sequence accuracy; ties: higher token accuracy, then the lower rate).
"""
import json
import pathlib
import re
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_health as rh

NAME = re.compile(r"^e4z_(mamba|transformer)_p16_lr([0-9.e+-]+)_s0$")
THRESHOLD = 0.9


def load(root, health=None):
    runs = []
    for d in sorted(pathlib.Path(root).iterdir()):
        m = NAME.match(d.name)
        if not m:
            continue
        r = {"run": d.name, "model": m.group(1), "lr": float(m.group(2)), "seq_acc": None, "token_acc": None, "steps": None}
        if not (d / "summary.json").exists() or not (d / "metrics.jsonl").exists():
            runs.append({**r, "failed": True, "reasons": ["no summary.json: crashed, timed out or cut"]})
            continue
        s = json.loads((d / "summary.json").read_text())
        h = rh.trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
        given = (health or {}).get(d.name)
        failed = given["failed"] if given else rh.numerically_failed(None, h["min_loss_scale"])
        runs.append({**r, "seq_acc": s["seq_acc"], "token_acc": s["token_acc"], "steps": s["steps"], "failed": failed,
                     "reasons": given["reasons"] if given else rh.reasons({**h, "params_all_finite": None}),
                     "params_all_finite": given.get("params_all_finite") if given else None, "min_loss_scale": h["min_loss_scale"],
                     "stopped_at_step": h["stopped_at_step"], "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"],
                     "train_seconds": s.get("train_seconds")})
    return runs


def best_lr(runs):
    """The transformer's best learnable rate, or None if no healthy transformer run reached THRESHOLD."""
    ok = [r for r in runs if r["model"] == "transformer" and not r["failed"] and r["seq_acc"] >= THRESHOLD]
    return min(ok, key=lambda r: (-r["seq_acc"], -r["token_acc"], r["lr"]))["lr"] if ok else None


def decide(runs):
    lr = best_lr(runs)
    res = {"threshold": THRESHOLD, "transformer_learnable_lr": lr, "failed_runs": sorted(r["run"] for r in runs if r["failed"])}
    if lr is None:
        res.update(decision="report and stop: no healthy transformer run reached sequence accuracy 0.9 at 16 pairs", mamba_reading=None)
        return res
    res["decision"] = f"transformer learnable at lr {lr:g}: one Mamba run at that rate, then report and stop"
    mamba = [r for r in runs if r["model"] == "mamba" and r["lr"] == lr]
    if not mamba:
        res["mamba_reading"] = "not run"
    elif mamba[0]["failed"]:
        res["mamba_reading"] = "numerically failed: no reading"
    elif mamba[0]["seq_acc"] >= THRESHOLD:
        res["mamba_reading"] = "Mamba >= 0.9: job r's Mamba failure at 16 pairs was not a capacity limit of this model at these settings (one seed)"
    else:
        res["mamba_reading"] = ("Mamba < 0.9: the failure persists where the transformer's was removed; consistent with, not evidence of, a capacity limit "
                                "(one seed; the rate was chosen on the transformer)")
    return res


def table(runs):
    f = lambda v: "-" if v is None else f"{v:.3f}"
    out = ["| model | lr | steps | sequence accuracy | token accuracy | min loss scale | healthy |", "|---|---|---|---|---|---|---|"]
    for r in sorted(runs, key=lambda r: (r["model"] != "transformer", r["lr"])):
        scale = "-" if r.get("min_loss_scale") is None else f"{r['min_loss_scale']:g}"
        out.append(f"| {r['model']} | {r['lr']:g} | {r['steps'] or '-'} | {f(r['seq_acc'])} | {f(r['token_acc'])} | {scale} | {'no' if r['failed'] else 'yes'} |")
    return "\n".join(out) + "\n"


def main(root, record, prefix):
    rec = json.loads(pathlib.Path(record).read_text()) if record and pathlib.Path(record).exists() else {}
    runs = load(root, {r["run"]: r["health"] for r in rec.get("runs", []) if "health" in r})
    res = {**decide(runs), "runs": runs}
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1))
    pathlib.Path(prefix + ".md").write_text(table(runs))
    print(res["decision"], "|", res["mamba_reading"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
