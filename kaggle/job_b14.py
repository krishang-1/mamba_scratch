"""Job B14: instrumented re-run of the E1 Mamba lr 1e-3 seed 1 configuration that went NaN (scripts/diagnose_fp16.py), kernel scan then fast scan, ONE GPU, in series.

Budget: at most 0.5 GPU-h in total. Each run stops at the first overflow streak, at 15,000 steps, or at its own time cap; the caps add up to 1,500 s
(the script's own timers are summed into gpu_seconds_total). Results: /kaggle/working/b14/<scan>/ and /kaggle/working/job_b14_results.json.
"""
import base64, io, json, os, shutil, subprocess, sys, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
z = zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)))
shutil.rmtree(REPO, ignore_errors=True)
z.extractall(REPO)
R = {"runs": {}}
try:
    import torch, triton
    R["environment"] = {"python": sys.version.split()[0], "torch": torch.__version__, "triton": triton.__version__, "gpu": torch.cuda.get_device_name(0)}
except BaseException as e:
    R["environment_error"] = f"{type(e).__name__}: {e}"
print(R, flush=True)

CAPS = {"kernel": 700, "fast": 800}
for scan in ("kernel", "fast"):
    out = os.path.join(WORK, "b14", scan)
    t = time.time()
    p = subprocess.run([sys.executable, "scripts/diagnose_fp16.py", "--scan", scan, "--out", out, "--max-seconds", str(CAPS[scan])],
                       cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}, capture_output=True, text=True)
    R["runs"][scan] = {"returncode": p.returncode, "seconds": round(time.time() - t, 1), "stdout_tail": p.stdout[-1500:], "stderr_tail": p.stderr[-2500:]}
    print(scan, R["runs"][scan], flush=True)
R["gpu_seconds_total"] = round(sum(r["seconds"] for r in R["runs"].values()), 1)
R["total_seconds"] = round(time.time() - T0, 1)
json.dump(R, open(os.path.join(WORK, "job_b14_results.json"), "w"), indent=1)
shutil.rmtree(REPO, ignore_errors=True)
print(R["gpu_seconds_total"], "GPU seconds", flush=True)
