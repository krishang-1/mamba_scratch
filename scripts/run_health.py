"""Numerical health per run, from metrics.jsonl (and ckpt.pt when a checkpoint root is given).

    .venv\\Scripts\\python.exe scripts\\run_health.py results\\e1_e2a_runs results\\e1_e2a_health.json [CKPT_ROOT]

A run is "numerically failed" if its parameters are non-finite at the end, or if its fp16 loss scale fell below 1 at any logged point.
A scale below 1 means the scaler kept finding inf/nan and halving; a healthy run's scale only grows from its initial 65536 (it can dip
and recover, but never below 1). The rule does not look at accuracy, so a run can be flagged and still have learned the task.
Without CKPT_ROOT the parameter test is unknown (None) and only the scale rule is applied.
"""
import json
import math
import pathlib
import sys


def trace_health(rows):
    """rows: parsed metrics.jsonl records. Returns the facts that need no checkpoint."""
    tr = [r for r in rows if "grad_norm" in r]
    bad = [r["step"] for r in tr if not (math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]))]
    scales = [r["loss_scale"] for r in tr]
    below = [r["step"] for r in tr if r["loss_scale"] < 1.0]
    return {"logged_points": len(tr), "nonfinite_logged_points": len(bad), "first_nonfinite_step": bad[0] if bad else None,
            "last_train_loss": tr[-1]["loss"], "final_loss_scale": scales[-1], "min_loss_scale": min(scales),
            "first_step_scale_below_1": below[0] if below else None,
            "stopped_at_step": next((r["step"] for r in rows if r.get("stopped_loss_scale_below_1")), None), **headroom(rows)}


HEADROOM_FLAG = 0.5       # EXPERIMENTS.md Amendment 4: flag a run whose largest fp16 activation passed half of the fp16 maximum (65,504)


def headroom(rows):
    """From the `fp16_headroom` rows written by mamba.train.HeadroomProbe ({tensor: [dtype, |max| / 65504]}). Not part of the failure rule: a warning.
    fp32 tensors are reported separately: a value above 1.0 there is a value that would have overflowed in fp16 (the B14 mechanism)."""
    best = {"float16": (0.0, None, None), "float32": (0.0, None, None)}
    n = 0
    for r in rows:
        for name, (dtype, frac) in r.get("fp16_headroom", {}).items():
            n += 1
            if dtype in best and frac > best[dtype][0]:
                best[dtype] = (frac, name, r["step"])
    return {"headroom_tensors_logged": n, "max_fp16_fraction": best["float16"][0], "max_fp16_tensor": best["float16"][1], "max_fp16_step": best["float16"][2],
            "max_fp32_fraction_of_fp16_limit": best["float32"][0], "max_fp32_tensor": best["float32"][1], "max_fp32_step": best["float32"][2],
            "headroom_flag": best["float16"][0] > HEADROOM_FLAG}


def numerically_failed(params_all_finite, min_loss_scale):
    """params_all_finite may be None (unknown); then only the scale rule counts."""
    return params_all_finite is False or min_loss_scale < 1.0


def reasons(h):
    out = []
    if h.get("params_all_finite") is False:
        out.append("non-finite parameters")
    if h["min_loss_scale"] < 1.0:
        out.append(f"loss scale fell to {h['min_loss_scale']:.2g}")
    return out


def main(root, dest, ckroot=None):
    out = {}
    for d in sorted(pathlib.Path(root).iterdir()):
        h = trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
        s = json.loads((d / "summary.json").read_text())
        h.update(final_eval_token_acc=s["token_acc"], final_eval_seq_acc=s["seq_acc"], script_seconds=s["script_seconds"], planned_steps=s["steps"])
        if ckroot is not None and (pathlib.Path(ckroot) / d.name / "ckpt.pt").exists():
            import torch
            ck = torch.load(pathlib.Path(ckroot) / d.name / "ckpt.pt", map_location="cpu", weights_only=False)
            steps = sorted({int(v["step"]) for v in ck["opt"]["state"].values()})
            h.update(params_all_finite=all(torch.isfinite(v).all().item() for v in ck["model"].values()),
                     optimizer_steps_applied=steps[-1] if steps else 0, final_scaler_scale=ck["scaler"]["scale"])
        else:
            h["params_all_finite"] = None
        h["collapsed"] = not math.isfinite(h["last_train_loss"])
        h["numerically_failed"] = numerically_failed(h["params_all_finite"], h["min_loss_scale"])
        h["failure_reasons"] = reasons(h)
        out[d.name] = h
    pathlib.Path(dest).write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        print(f"{k:30s} failed={str(v['numerically_failed']):5s} {'; '.join(v['failure_reasons']) or 'healthy':45s} acc={v['final_eval_seq_acc']:.3f}"
              + (f"  FP16 HEADROOM FLAG ({v['max_fp16_tensor']} {v['max_fp16_fraction']:.2f} at step {v['max_fp16_step']})" if v["headroom_flag"] else ""))
    return out


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
