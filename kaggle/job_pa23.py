"""Job pa23: the probes run before Amendment 23 is written (scripts/probe_a23.py: packing k = 1 to 4, the 64-pair step time, determinism)
on Kaggle's two T4s. Job pa23cpu: the same script with --dry cpu in a CPU-only session (no GPU quota), to check it end to end first.

Results: /kaggle/working/probe_a23/probe_a23.json and the probe runs' metrics (ckpt.pt stays on Kaggle), /kaggle/working/job_pa23.log.
"""
import base64, io, os, subprocess, sys, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
DRY = globals().get("DRY")                           # "cpu" in job pa23cpu (prepended by build_job.py)
try:
    REPO = os.path.join(WORK, "repo")
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
except NameError:                                    # local run: no payload, use the checkout
    REPO = os.getcwd()
cmd = [sys.executable, os.path.join(REPO, "scripts", "probe_a23.py"), os.path.join(WORK, "probe_a23")] + (["--dry", DRY] if DRY else [])
with open(os.path.join(WORK, "job_pa23.log"), "w") as log:
    smi = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout if not DRY else "no GPU (dry)\n"
    log.write(f"commit {globals().get('COMMIT')} dirty {globals().get('DIRTY')} cpus {os.cpu_count()}\n{smi}{cmd}\n")
    log.flush()
    rc = subprocess.run(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    log.write(f"returncode {rc} session_seconds {time.time() - T0:.1f}\n")
print(open(os.path.join(WORK, "job_pa23.log")).read()[-3000:])
