"""Training-health facts per run from metrics.jsonl: non-finite logged losses or gradient norms, the first one, the loss scale at the end, the smallest scale.

    .venv\\Scripts\\python.exe scripts\\run_health.py results\\e1_e2a_runs results\\e1_e2a_health.json [CKPT_ROOT]
'collapsed' = the last logged training loss is not finite (it never looks at evaluation accuracy). With CKPT_ROOT (a directory of run directories that
still hold ckpt.pt) it also reports whether every parameter is finite and how many optimizer steps were applied (Adam's step counter; the loss scaler skips a
step when it sees a non-finite gradient, so steps - applied = skipped steps).
"""
import json
import math
import pathlib
import sys

root, dest = pathlib.Path(sys.argv[1]), sys.argv[2]
ckroot = pathlib.Path(sys.argv[3]) if len(sys.argv) > 3 else None
out = {}
for d in sorted(root.iterdir()):
    tr = [r for r in map(json.loads, (d / "metrics.jsonl").open()) if "grad_norm" in r]
    bad = [r["step"] for r in tr if not (math.isfinite(r["loss"]) and math.isfinite(r["grad_norm"]))]
    scales = [r["loss_scale"] for r in tr]
    s = json.loads((d / "summary.json").read_text())
    out[d.name] = {"logged_points": len(tr), "nonfinite_logged_points": len(bad), "first_nonfinite_step": bad[0] if bad else None,
                   "last_train_loss": tr[-1]["loss"], "final_loss_scale": scales[-1], "min_loss_scale": min(scales),
                   "collapsed": not math.isfinite(tr[-1]["loss"]), "final_eval_token_acc": s["token_acc"], "final_eval_seq_acc": s["seq_acc"],
                   "script_seconds": s["script_seconds"]}
    if ckroot is not None and (ckroot / d.name / "ckpt.pt").exists():
        import torch
        ck = torch.load(ckroot / d.name / "ckpt.pt", map_location="cpu", weights_only=False)
        steps = sorted({int(v["step"]) for v in ck["opt"]["state"].values()})
        out[d.name].update(params_all_finite=all(torch.isfinite(v).all().item() for v in ck["model"].values()), optimizer_steps_applied=steps[-1] if steps else 0,
                           planned_steps=s["steps"], final_scaler_scale=ck["scaler"]["scale"])
pathlib.Path(dest).write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"{k:30s} collapsed={str(v['collapsed']):5s} nonfinite_logs={v['nonfinite_logged_points']:3d} first={v['first_nonfinite_step']} min_scale={v['min_loss_scale']:.2g} "
          f"final_acc={v['final_eval_seq_acc']:.3f} params_finite={v.get('params_all_finite')} applied={v.get('optimizer_steps_applied')}/{v.get('planned_steps')}")
