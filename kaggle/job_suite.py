"""Job suite: in a CPU-only Kaggle session with internet, clone main at HEAD from GitHub (a fresh clone, not the embedded payload), record
its commit, install the test requirements as CI does (tokenizers 0.23.3), run the full CPU test suite and make_all_tables.py, and record the counts.

Results: /kaggle/working/job_suite.json and /kaggle/working/job_suite.log.
"""
import json, os, platform, re, subprocess, sys, time

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
CLONE = os.path.join(WORK, "clone")
LOG = open(os.path.join(WORK, "job_suite.log"), "w")
R = {"payload_commit": globals().get("COMMIT"), "python": platform.python_version(), "cpu_count": os.cpu_count()}


def sh(cmd, cwd=None):
    t = time.time()
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    LOG.write(f"$ {' '.join(cmd)}\n{p.stdout[-20000:]}\n{p.stderr[-5000:]}\nreturncode {p.returncode} ({time.time() - t:.1f} s)\n\n")
    LOG.flush()
    return p


def save():
    R["session_seconds"] = round(time.time() - T0, 1)
    open(os.path.join(WORK, "job_suite.json"), "w").write(json.dumps(R, indent=1))


R["clone_rc"] = sh(["git", "clone", "--depth", "1", "https://github.com/krishang-1/mamba_scratch.git", CLONE]).returncode
R["head"] = sh(["git", "rev-parse", "HEAD"], cwd=CLONE).stdout.strip()
R["pip_rc"] = sh([sys.executable, "-m", "pip", "install", "-q", "numpy>=1.26", "pytest>=8.0", "matplotlib", "tokenizers==0.23.3"]).returncode
import torch  # noqa: E402
R["torch"] = torch.__version__
save()
p = sh([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-q"], cwd=CLONE)
m = {k: int(v) for v, k in re.findall(r"(\d+) (passed|failed|skipped|error|errors|deselected)", p.stdout.splitlines()[-1] if p.stdout.strip() else "")}
R["pytest"] = {"returncode": p.returncode, "counts": m, "summary": p.stdout.strip().splitlines()[-1] if p.stdout.strip() else ""}
save()
t = sh([sys.executable, "scripts/make_all_tables.py"], cwd=CLONE)
R["make_all_tables"] = {"returncode": t.returncode, "same": t.stdout.count("same"), "lines": t.stdout.strip().splitlines()[-40:]}
save()
print(json.dumps({k: R[k] for k in ("head", "pytest", "session_seconds")}, indent=1))
