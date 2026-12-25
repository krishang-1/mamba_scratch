"""Job a22: Amendment 22 (C6 in the Zoology format at 16 pairs, then 64 pairs if the budget allows) on Kaggle's two T4s: scripts/run_a22.py
with a wall-clock cap of 9,000 s (the session is pushed with -t 9300; the user's cap for the evening, Amendment 22d).

Results: /kaggle/working/e4z_a22_runs/<run>/ (summary.json, metrics.jsonl, config.json; ckpt.pt stays on Kaggle), /kaggle/working/a22_record.json,
/kaggle/working/job_a22.log. Local dry run (no GPU): JOB_A22_DRY=fake or cpu, from the repo root.
"""
import base64, io, os, subprocess, sys, time, zipfile

A22_APPROVED = True          # Amendment 22d: within the user's 6.0 GPU-h for 2026-12-25 evening and the cap rule of that goal; committed with the amendment, before the run
CAP_S = 9000
T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
DRY = os.environ.get("JOB_A22_DRY")
try:
    REPO = os.path.join(WORK, "repo")
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
except NameError:                                    # local dry run: no payload, use the checkout
    REPO = os.getcwd()
assert A22_APPROVED
cmd = [sys.executable, os.path.join(REPO, "scripts", "run_a22.py"), os.path.join(WORK, "e4z_a22_runs"), os.path.join(WORK, "a22_record.json"),
       "--cap-s", str(CAP_S - (time.time() - T0))] + (["--dry", DRY] if DRY else [])
with open(os.path.join(WORK, "job_a22.log"), "w") as log:
    log.write(f"commit {globals().get('COMMIT')} dirty {globals().get('DIRTY')}\n{cmd}\n")
    log.flush()
    rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    log.write(f"returncode {rc} session_seconds {time.time() - T0:.1f}\n")
print(open(os.path.join(WORK, "job_a22.log")).read()[-3000:])
