"""Job D: GPU validation of the training path, throughput and generation timing on the T4. Runs on Kaggle, not on the laptop.

An fp16-AMP smoke training of both models on cuda, train-step throughput
for the planned presets, generation latency. NOT a training sweep. Results: /kaggle/working/job_d_results.json and
/kaggle/working/{train_step,generate,smoke}/ . Self-imposed limit: 25 minutes.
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


@step("full_suite_on_gpu_machine")
def _():
    """Whole default suite, kernel tests included, plus the BPE test (the `tokenizers` package exists here, not on the laptop)."""
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs"], capture_output=True, text=True, timeout=900, cwd=REPO)
    return {"returncode": r.returncode, "tail": r.stdout[-1500:]}


@step("amp_smoke_training_on_cuda")
def _():
    """Selective copy, tiny: fp16 autocast + GradScaler, mamba with the kernel backend and the transformer. Loss must fall."""
    code = """
import json, sys, torch
sys.path.insert(0, '.')
from mamba import MambaConfig, MambaLM, RunConfig
from mamba.baseline import TransformerLM, match_to_mamba
from mamba.config import TrainConfig
from mamba.data import SelectiveCopyTask, selective_copy_batch
from mamba.train import train
task = SelectiveCopyTask(seq_len=64, vocab=8, n_memorize=4)
out = {}
for label in ('mamba_kernel', 'mamba_fast', 'transformer'):
    mcfg = MambaConfig(d_model=32, n_layer=2, vocab_size=8, d_state=8, scan='kernel' if label == 'mamba_kernel' else 'fast')
    torch.manual_seed(0)
    model = MambaLM(mcfg) if label.startswith('mamba') else TransformerLM(match_to_mamba(mcfg, 32, 2, 2, tol=0.1))
    cfg = TrainConfig(steps=300, batch_size=32, lr=3e-3, warmup_steps=20, log_every=50, eval_every=100, eval_batches=8, ckpt_every=300, amp=True)
    res = train(model, lambda s, i: selective_copy_batch(task, 32, 0, s, i), cfg, RunConfig(name=label, out_dir='/kaggle/working/smoke'), device='cuda')
    out[label] = res
print(json.dumps(out))
"""
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=900, cwd=REPO)
    res = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    return {"returncode": r.returncode, "results": res, "stderr_tail": r.stderr[-1500:]}


@step("train_step_throughput")
def _():
    r = subprocess.run([sys.executable, "scripts/bench_train_step.py", "--out", os.path.join(WORK, "train_step")],
                       capture_output=True, text=True, timeout=1200, cwd=REPO)
    return {"returncode": r.returncode, "tail": (r.stdout + r.stderr)[-3500:]}


@step("generation_latency")
def _():
    r = subprocess.run([sys.executable, "scripts/bench_generate.py", "--device", "cuda", "--d-model", "256", "--n-layer", "4",
                        "--vocab", "256", "--lengths", "256", "1024", "4096", "16384", "--reps", "50", "--out", os.path.join(WORK, "generate")],
                       capture_output=True, text=True, timeout=900, cwd=REPO)
    return {"returncode": r.returncode, "tail": (r.stdout + r.stderr)[-2500:]}


R["total_seconds"] = round(time.time() - T0, 1)
json.dump(R, open(os.path.join(WORK, "job_d_results.json"), "w"), indent=1)
print("TOTAL", R["total_seconds"], "s")
