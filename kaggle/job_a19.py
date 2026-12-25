"""Job a19: Amendment 19 (MQAR 16 pairs, Zoology format, exploratory pilot) on Kaggle, as Amendment 21a sets it: scripts/run_a19.py with two lanes and
a wall-clock cap of 8,700 s (the session is pushed with -t 9000; the user's 2.5 h of Kaggle charge). Report and stop: nothing else runs.

Results: /kaggle/working/e4z_a19_runs/<run>/ (summary.json, metrics.jsonl, config.json; ckpt.pt stays on Kaggle), /kaggle/working/a19_record.json,
/kaggle/working/job_a19.log. Local dry run (no GPU): JOB_A19_DRY=fake or cpu, from the repo root.
"""
import base64, io, os, subprocess, sys, time, zipfile

A19_APPROVED = True          # Amendment 21a: approved by the user 2026-12-25, at most 2.5 GPU-h of Kaggle charge; committed with the amendment, before the run
CAP_S = 8700
T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
DRY = os.environ.get("JOB_A19_DRY")
try:
    REPO = os.path.join(WORK, "repo")
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
except NameError:                                    # local dry run: no payload, use the checkout
    REPO = os.getcwd()
assert A19_APPROVED
cmd = [sys.executable, os.path.join(REPO, "scripts", "run_a19.py"), os.path.join(WORK, "e4z_a19_runs"), os.path.join(WORK, "a19_record.json"),
       "--cap-s", str(CAP_S - (time.time() - T0)), "--cap-kind", "wall", "--lanes", "2"] + (["--dry", DRY] if DRY else [])
with open(os.path.join(WORK, "job_a19.log"), "w") as log:
    log.write(f"commit {globals().get('COMMIT')} dirty {globals().get('DIRTY')}\n{cmd}\n")
    log.flush()
    rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    log.write(f"returncode {rc} session_seconds {time.time() - T0:.1f}\n")
print(open(os.path.join(WORK, "job_a19.log")).read()[-3000:])
