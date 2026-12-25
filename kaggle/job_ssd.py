"""Job ssd: the Mamba-2 SSD Triton kernel (mamba/ssd_triton.py) on Kaggle's two T4s, block 1 of 2026-12-25. Cap: the user's 1.5 GPU-h of Kaggle charge
(session wall-clock): pushed with -t 5400; this script starts no planted bug after MUT_LIMIT_S and runs the benchmark last.

PART "full" (default):
  1. environment: GPUs, torch, Triton, CUDA, CPUs, memory.
  2. at once: GPU 0 runs tests/test_ssd_kernel.py (every test; per-test outcome from pytest's junit xml); GPU 1 runs the planted bugs of
     scripts/ssd_kernel_mutants.py one at a time, each in a scratch copy of the code, with pytest -x on the same file. GPU 0 joins the planted bugs
     when its test run ends. A planted bug is caught if the tests fail, or if they run longer than MUT_TIMEOUT_S (a hang). The planted-bug count is
     meaningful only if GPU 0's run of the unchanged code passed; the record says whether it did.
  3. the benchmark (scripts/bench_ssd.py) on GPU 0, after the planted bugs, with nothing else running.
PART "rerun": only the tests named in SELECT (pytest node ids), on GPU 0; nothing else. build_job.py prepends PART and SELECT.
PART "bench": only the benchmark, on GPU 0, nothing else running (a repeat of the benchmark; job ssdb).

Results in /kaggle/working: job_ssd.json (everything but the benchmark rows), bench_ssd.json, job_ssd.log.
"""
import base64, io, json, os, platform, queue, shutil, subprocess, sys, tempfile, threading, time, zipfile
import xml.etree.ElementTree as ET

T0 = time.time()
MUT_LIMIT_S = 3600
MUT_TIMEOUT_S = 600
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
try:
    PART
except NameError:
    PART, SELECT = "full", []
sys.path.insert(0, os.path.join(REPO, "scripts"))
from ssd_kernel_mutants import F, MUTANTS  # noqa: E402

LOG = open(os.path.join(WORK, "job_ssd.log"), "w")
R = {"commit": globals().get("COMMIT"), "dirty": globals().get("DIRTY"), "part": PART, "select": SELECT, "mutants": []}
lock = threading.Lock()


def log(*a):
    with lock:
        LOG.write(f"[{time.time() - T0:7.1f}] " + " ".join(map(str, a)) + "\n")
        LOG.flush()


def save():
    with lock:
        R["session_seconds"] = round(time.time() - T0, 1)
        tmp = os.path.join(WORK, "job_ssd.json.tmp")
        json.dump(R, open(tmp, "w"), indent=1)
        os.replace(tmp, os.path.join(WORK, "job_ssd.json"))


def sh(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def env(gpu):
    return {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": REPO}


def environment():
    import torch, triton
    R["environment"] = {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda, "triton": triton.__version__,
                        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                        "capability": list(torch.cuda.get_device_capability(0)), "nvidia_smi": sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv"),
                        "nproc": os.cpu_count(), "mem": sh("free -m | head -2"), "disk": sh("df -h /kaggle/working | tail -1")}
    save()


def tests(targets, gpu, tag):
    xml = os.path.join(WORK, f"junit_{tag}.xml")
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", *targets, "-q", "-p", "no:cacheprovider", f"--junitxml={xml}", "-rfE"], cwd=REPO, env=env(gpu),
                       capture_output=True, text=True)
    cases = []
    for c in ET.parse(xml).getroot().iter("testcase"):
        bad = [e for e in c if e.tag in ("failure", "error", "skipped")]
        cases.append({"test": f"{c.get('classname')}::{c.get('name')}", "seconds": float(c.get("time", 0)), "outcome": bad[0].tag if bad else "passed",
                      "message": (bad[0].get("message") or "")[:600] if bad else ""})
    out = {"returncode": r.returncode, "seconds": round(time.time() - t, 1), "summary": (r.stdout.strip().splitlines() or [""])[-1],
           "counts": {k: sum(c["outcome"] == k for c in cases) for k in ("passed", "failure", "error", "skipped")}, "cases": cases,
           "tail": (r.stdout + r.stderr)[-3000:] if r.returncode else ""}
    log(tag, out["summary"])
    return out


def mutant_worker(gpu, q):
    tmp = tempfile.mkdtemp()
    while True:
        try:
            i, (name, old, new) = q.get_nowait()
        except queue.Empty:
            return
        if time.time() - T0 > MUT_LIMIT_S:
            rec = {"name": name, "result": "not run (time limit)"}
        else:
            work = os.path.join(tmp, "w")
            shutil.rmtree(work, ignore_errors=True)
            shutil.copytree(REPO, work, ignore=shutil.ignore_patterns("__pycache__"))
            p = os.path.join(work, F)
            src = open(p).read()
            if src.count(old) != 1:
                rec = {"name": name, "result": "bad pattern"}
            else:
                open(p, "w").write(src.replace(old, new))
                t = time.time()
                try:
                    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_ssd_kernel.py", "-x", "-q", "-p", "no:cacheprovider", "--tb=line"], cwd=work,
                                       env={**env(gpu), "PYTHONPATH": work}, capture_output=True, text=True, timeout=MUT_TIMEOUT_S)
                    lines = r.stdout.strip().splitlines()
                    rec = {"name": name, "result": "caught" if r.returncode else "SURVIVED", "returncode": r.returncode,
                           "summary": lines[-1] if lines else "", "first_failure": next((l for l in lines if "Error" in l or "FAILED" in l), "")[:400]}
                except subprocess.TimeoutExpired:
                    rec = {"name": name, "result": "caught (timeout)"}
                rec.update(seconds=round(time.time() - t, 1), gpu=gpu)
        rec["index"] = i
        with lock:
            R["mutants"].append(rec)
        log("mutant", gpu, rec["result"], name)
        save()


def main():
    environment()
    if PART == "rerun":
        R["tests"] = tests(SELECT, 0, "rerun")
        save()
        return
    if PART == "bench":
        bench()
        return
    q = queue.Queue()
    for item in enumerate(MUTANTS):
        q.put(item)
    w1 = threading.Thread(target=mutant_worker, args=(1, q))
    w1.start()
    R["tests"] = tests(["tests/test_ssd_kernel.py"], 0, "full")
    R["baseline_passed"] = R["tests"]["returncode"] == 0
    save()
    mutant_worker(0, q)
    w1.join()
    R["mutants"].sort(key=lambda m: m["index"])
    res = [m["result"] for m in R["mutants"]]
    R["mutant_summary"] = {"total": len(MUTANTS), "caught": sum(r.startswith("caught") for r in res), "survived": res.count("SURVIVED"),
                           "not_run": sum(r.startswith("not run") for r in res), "bad_pattern": res.count("bad pattern")}
    log("mutants", R["mutant_summary"])
    save()
    bench()


def bench():
    t = time.time()
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "bench_ssd.py"), os.path.join(WORK, "bench_ssd.json")], cwd=REPO, env=env(0),
                       capture_output=True, text=True)
    R["bench"] = {"returncode": r.returncode, "seconds": round(time.time() - t, 1), "tail": (r.stdout + r.stderr)[-3000:] if r.returncode else ""}
    log("bench", R["bench"]["returncode"], R["bench"]["seconds"])
    save()


try:
    main()
finally:
    save()
    log("end", R.get("session_seconds"))
    print(open(os.path.join(WORK, "job_ssd.log")).read()[-4000:])
