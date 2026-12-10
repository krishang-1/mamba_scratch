"""Job B: kernel correctness tests and benchmark on the T4. Runs on Kaggle, not on the laptop.

Runs tests/test_ssm_kernel.py (GPU tests), then scripts/bench_scan.py. Every step is wrapped so one failure does not
hide the others. Results: /kaggle/working/job_b_results.json and /kaggle/working/bench/ . Self-imposed limit: 25 minutes.
"""
import base64, io, json, os, shutil, subprocess, sys, time, traceback, zipfile

T0 = time.time()
LIMIT_S = 25 * 60
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
R = {}


def step(name):
    def deco(fn):
        if time.time() - T0 > LIMIT_S:
            R[name] = {"status": "skipped: time limit"}
            return fn
        t = time.time()
        try:
            R[name] = {"status": "ok", **(fn() or {})}
        except BaseException as e:
            R[name] = {"status": "error", "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()[-1500:]}
        R[name]["seconds"] = round(time.time() - t, 2)
        print(name, json.dumps(R[name])[:600], flush=True)
        return fn
    return deco


def unpack():
    z = zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)))
    shutil.rmtree(REPO, ignore_errors=True)
    z.extractall(REPO)


@step("environment")
def _():
    import torch
    out = {"python": sys.version.split()[0], "torch": torch.__version__, "torch_cuda": torch.version.cuda,
           "cuda_available": torch.cuda.is_available()}
    if torch.cuda.is_available():
        out["gpu_count"] = torch.cuda.device_count()
        out["gpu"] = torch.cuda.get_device_name(0)
        out["capability"] = list(torch.cuda.get_device_capability(0))
        out["smem_per_block_optin_kb"] = torch.cuda.get_device_properties(0).shared_memory_per_block_optin // 1024
    try:
        import triton
        out["triton"] = triton.__version__
    except Exception as e:
        out["triton"] = f"import failed: {e}"
    try:
        out["nvidia_smi"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                                           capture_output=True, text=True).stdout.strip()
    except OSError as e:
        out["nvidia_smi"] = f"unavailable: {e}"
    return out


unpack()
os.chdir(REPO)
sys.path.insert(0, REPO)


@step("kernel_tests")
def _():
    r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_ssm_kernel.py", "-v", "-p", "no:cacheprovider", "--tb=short", "-m", "gpu or not gpu"],
                       capture_output=True, text=True, timeout=900, cwd=REPO)
    open(os.path.join(WORK, "kernel_tests.txt"), "w").write(r.stdout + r.stderr)
    lines = r.stdout.splitlines()
    return {"returncode": r.returncode, "summary": lines[-1] if lines else "", "failures": [l for l in lines if "FAILED" in l][:40],
            "tail": r.stdout[-3000:]}


@step("cpu_suite_unchanged_on_gpu_machine")
def _():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--ignore=tests/test_ssm_kernel.py"],
                       capture_output=True, text=True, timeout=600, cwd=REPO)
    return {"returncode": r.returncode, "tail": r.stdout[-400:]}


@step("benchmark")
def _():
    r = subprocess.run([sys.executable, "scripts/bench_scan.py", "--out", os.path.join(WORK, "bench")],
                       capture_output=True, text=True, timeout=900, cwd=REPO)
    return {"returncode": r.returncode, "tail": (r.stdout + r.stderr)[-3500:]}


R["total_seconds"] = round(time.time() - T0, 1)
json.dump(R, open(os.path.join(WORK, "job_b_results.json"), "w"), indent=1)
print("TOTAL", R["total_seconds"], "s")
