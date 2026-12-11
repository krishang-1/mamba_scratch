"""Packs the summaries and evaluation curves of an amendment job (Job G or H) into one small JSON for results/.
    .venv\\Scripts\\python.exe scripts\\pack_job_results.py runs\\kaggle_g job_g_results.json results\\t4_amend2_job_g.json"""
import json, pathlib, sys

root, job_file, dest = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3]
job = json.loads((root / job_file).read_text())
out = {"environment": job.get("environment"), "job_total_seconds": job["total_seconds"],
       "lane_seconds": {str(k): {"runs": v["runs"], "returncode": v["returncode"], "seconds": v["seconds"]} for k, v in job["lanes"].items()}, "runs": {}}
for d in sorted((root / "amend2").iterdir()):
    rows = [json.loads(l) for l in (d / "metrics.jsonl").open()]
    out["runs"][d.name] = {"summary": json.loads((d / "summary.json").read_text()),
                           "eval_curve": [{k: r[k] for k in ("step", "eval_loss", "eval_token_acc", "eval_seq_acc")} for r in rows if "eval_token_acc" in r],
                           "min_loss_scale": min(r["loss_scale"] for r in rows if "loss_scale" in r),
                           "any_nonfinite_loss": any(r["loss"] != r["loss"] for r in rows if "grad_norm" in r)}
pathlib.Path(dest).write_text(json.dumps(out, indent=1))
print("wrote", dest)
