"""Job ssdt: the SSD kernel tile sweep of Amendment 24 (scripts/sweep_ssd_tiles.py) on one T4, cap 0.7 GPU-h (the user's, 2026-12-25 night).

Results: /kaggle/working/ssdt/sweep_ssd_tiles.json and one bench_*.json per setting, /kaggle/working/job_ssdt.log.
"""
import base64, io, os, subprocess, sys, time, zipfile

SSDT_APPROVED = True          # Amendment 24: cap 0.7 GPU-h, approved by the user for block 4 of the goal of 2026-12-25 night
CAP_S = 2400                  # sweep and tests inside 2,400 s of driver time; the session is pushed with -t 2520 (0.7 h)
T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
try:
    REPO = os.path.join(WORK, "repo")
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
except NameError:
    REPO = os.getcwd()
assert SSDT_APPROVED
cmd = [sys.executable, os.path.join(REPO, "scripts", "sweep_ssd_tiles.py"), os.path.join(WORK, "ssdt"), "--cap-s", str(CAP_S - (time.time() - T0))]
with open(os.path.join(WORK, "job_ssdt.log"), "w") as log:
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout
    log.write(f"commit {globals().get('COMMIT')} dirty {globals().get('DIRTY')}\n{smi}{cmd}\n")
    log.flush()
    rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0", "PYTHONPATH": REPO}).returncode
    log.write(f"returncode {rc} session_seconds {time.time() - T0:.1f}\n")
print(open(os.path.join(WORK, "job_ssdt.log")).read()[-3000:])
