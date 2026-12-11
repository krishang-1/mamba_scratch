"""Job F: the learnability check of EXPERIMENTS.md (scripts/learnability_check.py) on the T4. Runs on Kaggle, not on the laptop.

NOT an experiment result: one seed, 10% of the planned steps. Results: /kaggle/working/job_f_results.json and /kaggle/working/learnability/ .
Self-imposed limit: 30 minutes for the training script (estimated 10-14 minutes from the measured step times).
"""
import base64, io, json, os, shutil, subprocess, sys, time, traceback, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
R = {}


def unpack():
    z = zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)))
    shutil.rmtree(REPO, ignore_errors=True)
    z.extractall(REPO)


unpack()
os.chdir(REPO)
sys.path.insert(0, REPO)
try:
    import torch
    R["environment"] = {"python": sys.version.split()[0], "torch": torch.__version__, "cuda_available": torch.cuda.is_available(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    import triton
    R["environment"]["triton"] = triton.__version__
except BaseException as e:
    R["environment_error"] = f"{type(e).__name__}: {e}"
print(R, flush=True)

t = time.time()
try:
    r = subprocess.run([sys.executable, "scripts/learnability_check.py", "--out", os.path.join(WORK, "learnability")],
                       capture_output=True, text=True, timeout=30 * 60, cwd=REPO)
    R["learnability"] = {"returncode": r.returncode, "stdout_tail": r.stdout[-3500:], "stderr_tail": r.stderr[-1500:]}
except BaseException as e:
    R["learnability"] = {"error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
R["learnability"]["seconds"] = round(time.time() - t, 1)
print(json.dumps(R["learnability"])[:3000], flush=True)
R["total_seconds"] = round(time.time() - T0, 1)
json.dump(R, open(os.path.join(WORK, "job_f_results.json"), "w"), indent=1)
print("TOTAL", R["total_seconds"], "s")
