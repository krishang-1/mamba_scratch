"""Job C: plant bugs one at a time in mamba/ssm_triton.py and run the GPU kernel tests against each. Runs on Kaggle.

Results: /kaggle/working/job_c_results.json. Self-imposed limit: 30 minutes; mutants not reached are reported as not run.
"""
import base64, io, json, os, shutil, subprocess, sys, time, zipfile

T0 = time.time()
LIMIT_S = 30 * 60
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
sys.path.insert(0, os.path.join(REPO, "kaggle"))
from kernel_mutants import MUTANTS  # noqa: E402

CMD = [sys.executable, "-m", "pytest", "tests/test_ssm_kernel.py", "-x", "-q", "-p", "no:cacheprovider", "--tb=line"]
R = {"baseline": None, "mutants": []}


def run_tests(cwd):
    r = subprocess.run(CMD, capture_output=True, text=True, timeout=400, cwd=cwd)
    return r.returncode, (r.stdout.strip().splitlines() or [""])[-1] + " | " + " ".join(l for l in r.stdout.splitlines() if "Error" in l or "FAILED" in l)[:300]


try:
    rc, tail = run_tests(REPO)
    R["baseline"] = {"returncode": rc, "tail": tail}
    print("baseline", rc, tail, flush=True)
except subprocess.TimeoutExpired:
    R["baseline"] = {"returncode": "timeout"}

for name, old, new in MUTANTS:
    if time.time() - T0 > LIMIT_S or not R["baseline"] or R["baseline"]["returncode"] != 0:
        R["mutants"].append({"name": name, "result": "not run"})
        continue
    work = os.path.join(WORK, "mut")
    shutil.rmtree(work, ignore_errors=True)
    shutil.copytree(REPO, work)
    f = os.path.join(work, "mamba", "ssm_triton.py")
    src = open(f).read()
    if src.count(old) != 1:
        R["mutants"].append({"name": name, "result": "bad pattern"})
        continue
    open(f, "w").write(src.replace(old, new))
    t = time.time()
    try:
        rc, tail = run_tests(work)
        res = "SURVIVED" if rc == 0 else "caught"
    except subprocess.TimeoutExpired:
        rc, tail, res = None, "timeout", "caught (hang/timeout)"
    R["mutants"].append({"name": name, "result": res, "returncode": rc, "tail": tail, "seconds": round(time.time() - t, 1)})
    print(name, res, flush=True)

R["total_seconds"] = round(time.time() - T0, 1)
R["summary"] = {k: sum(m["result"].startswith(k) for m in R["mutants"]) for k in ("caught", "SURVIVED", "not run", "bad")}
json.dump(R, open(os.path.join(WORK, "job_c_results.json"), "w"), indent=1)
print(R["summary"])
