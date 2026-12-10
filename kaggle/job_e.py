"""Job E: train-step throughput for the remaining planned presets on the T4 (replaces guesses in the experiment costing). Runs on Kaggle, not on the laptop.

NOT a training run. Results: /kaggle/working/job_e_results.json and /kaggle/working/train_step/ . Self-imposed limit: 25 minutes.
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


@step("train_step_throughput")
def _():
    r = subprocess.run([sys.executable, "scripts/bench_train_step.py", "--out", os.path.join(WORK, "train_step"), "--presets",
                        "selective_copy_L512", "mqar_L256", "mqar_L512"], capture_output=True, text=True, timeout=900, cwd=REPO)
    return {"returncode": r.returncode, "tail": (r.stdout + r.stderr)[-3000:]}


R["total_seconds"] = round(time.time() - T0, 1)
json.dump(R, open(os.path.join(WORK, "job_e_results.json"), "w"), indent=1)
print("TOTAL", R["total_seconds"], "s")
