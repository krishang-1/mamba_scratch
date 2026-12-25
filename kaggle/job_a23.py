"""Jobs a23s1, a23s2, a23s3: the sessions of Amendment 23 (learning success at 16 pairs, N = 11 seeds per model, K = 3 runs per T4) on
Kaggle's two T4s, run by scripts/run_a23.py. build_job.py prepends SESSION, SESSION_CAP_S and DEADLINE_UTC per job.

Session 1 starts fresh. A later session mounts the previous session's output as a kernel source and copies its run folders (checkpoints
included) and record into /kaggle/working before the driver starts, so cut runs resume and finished runs are not repeated.
Results: /kaggle/working/e4z_a23_runs/<run>/ (summary.json, metrics.jsonl, positions.jsonl, config.json; ckpt.pt stays on Kaggle),
/kaggle/working/a23_record.json, /kaggle/working/job_a23.log.
"""
import base64, calendar, glob, io, json, os, shutil, subprocess, sys, time, zipfile

A23_APPROVED = True           # Amendment 23: 7.0 GPU-h in total, approved by the user (goal of 2026-12-25 night); committed with the amendment
N, K = 11, 3
EST = {"mamba": {"1": 2309.1, "2": 3673.8, "3": 5586.4}, "transformer": {"1": 2050.2, "2": 3613.9, "3": 5529.5}}   # job pa23, slowest copy, x 1.05
CAP_TOTAL_S = 7.0 * 3600
T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
DRY = os.environ.get("JOB_A23_DRY")
try:
    REPO = os.path.join(WORK, "repo")
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
except NameError:                                    # local dry run: no payload, use the checkout
    REPO = os.getcwd()
assert A23_APPROVED
runs, record = os.path.join(WORK, "e4z_a23_runs"), os.path.join(WORK, "a23_record.json")
log = open(os.path.join(WORK, "job_a23.log"), "w")
prev = sorted(glob.glob(os.path.join(os.environ.get("A23_INPUT", "/kaggle/input"), "**", "a23_record.json"), recursive=True))   # A23_INPUT: local dry runs
if SESSION > 1:
    assert prev, "no a23_record.json under /kaggle/input: the previous session's output was not attached"
    src = os.path.dirname(prev[0])
    shutil.copytree(os.path.join(src, "e4z_a23_runs"), runs, dirs_exist_ok=True)
    shutil.copy(prev[0], record)
    log.write(f"copied the previous session's output from {src}\n")
deadline = calendar.timegm(time.strptime(DEADLINE_UTC, "%Y-%m-%dT%H:%M:%S")) if DEADLINE_UTC else None
cmd = [sys.executable, os.path.join(REPO, "scripts", "run_a23.py"), runs, record, "--n", str(N), "--k", str(K), "--est", json.dumps(EST),
       "--cap-total-s", str(CAP_TOTAL_S), "--session-cap-s", str(SESSION_CAP_S - (time.time() - T0))]
cmd += ["--deadline", str(deadline)] if deadline else []
cmd += ["--dry", DRY] if DRY else []
smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if not DRY else "dry\n"
log.write(f"commit {globals().get('COMMIT')} dirty {globals().get('DIRTY')} session {SESSION}\n{smi}{cmd}\n")
log.flush()
rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
log.write(f"returncode {rc} session_seconds {time.time() - T0:.1f}\n")
log.close()
print(open(os.path.join(WORK, "job_a23.log")).read()[-3000:])
