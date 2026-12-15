"""Job B14b: validation of the B14 fix and the remaining diagnosis questions, ONE GPU, in series. Together with job B14 (941 s) the budget is 0.5 GPU-h = 1,800 s;
the caps below add up to 820 s.

 1. GPU tests of the fix (kernel path) and the CPU block tests                         (cap 120 s)
 2. the saved failing step (weights + batch of step 5,165) four ways: old/fixed mixer x fp32/fp16   (60 s)
 3. the FIXED model trained from step 0 with the probes on from step 4,500, to step 6,500 (the old model's failure was at 5,165 to 5,455)  (150 s)
 4. the OLD model the same way but not stopping at a streak, until a parameter is non-finite (160 s): how do overflow steps end in NaN weights?
 5. speed of one training step, old against fixed, E1 and E5 shapes                                (120 s)
 6. E2a (Selective Copying) seed 0 with the OLD mixer, instrumented from step 5,000: is its loss-scale collapse the same overflow?  (250 s)
Results: /kaggle/working/b14b/ and /kaggle/working/job_b14b_results.json.
"""
import base64, io, json, os, shutil, subprocess, sys, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
z = zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)))
shutil.rmtree(REPO, ignore_errors=True)
z.extractall(REPO)
OUT = os.path.join(WORK, "b14b")
os.makedirs(OUT, exist_ok=True)
R = {"steps": {}}
try:
    import torch, triton
    R["environment"] = {"python": sys.version.split()[0], "torch": torch.__version__, "triton": triton.__version__, "gpu": torch.cuda.get_device_name(0)}
except BaseException as e:
    R["environment_error"] = f"{type(e).__name__}: {e}"
print(R, flush=True)
EV = "b14_inputs/event_forward_05165.pt"
D = [sys.executable, "scripts/diagnose_fp16.py", "--scan", "kernel"]
STEPS = [
    ("tests", [sys.executable, "-m", "pytest", "tests/test_block.py", "tests/test_ssm_kernel.py", "-q", "-o", "addopts=", "-k", "gate_product or autocast or fp16"], 90),
    ("validate_event", [sys.executable, "scripts/validate_b14.py", EV, f"{OUT}/validate_event.json"], 60),
    ("fixed_scratch", D + ["--out", f"{OUT}/fixed_scratch", "--from-step", "4500", "--max-steps", "6500", "--streak", "0", "--ckpt-every", "100000", "--max-seconds", "140"], 150),
    ("legacy_scratch", D + ["--legacy-mixer", "--out", f"{OUT}/legacy_scratch", "--from-step", "4500", "--max-steps", "7000", "--streak", "0", "--ckpt-every", "100000", "--max-seconds", "150"], 160),
    ("bench", [sys.executable, "scripts/bench_b14_fix.py", f"{OUT}/bench.json"], 120),
    ("e2a_legacy", D + ["--task", "e2a", "--legacy-mixer", "--out", f"{OUT}/e2a_legacy", "--from-step", "5000", "--max-steps", "9000", "--ckpt-every", "100000", "--max-seconds", "215"], 230),
]
for name, cmd, cap in STEPS:
    t = time.time()
    try:
        p = subprocess.run(cmd, cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"}, capture_output=True, text=True, timeout=cap)
        R["steps"][name] = {"returncode": p.returncode, "stdout_tail": p.stdout[-1800:], "stderr_tail": p.stderr[-1500:]}
    except subprocess.TimeoutExpired as e:
        R["steps"][name] = {"returncode": "timeout", "stdout_tail": (e.stdout or b"")[-1500:].decode() if isinstance(e.stdout, bytes) else str(e.stdout)[-1500:]}
    R["steps"][name]["seconds"] = round(time.time() - t, 1)
    print(name, R["steps"][name]["returncode"], R["steps"][name]["seconds"], flush=True)
R["gpu_seconds_total"] = round(sum(s["seconds"] for s in R["steps"].values()), 1)
R["total_seconds"] = round(time.time() - T0, 1)
json.dump(R, open(os.path.join(WORK, "job_b14b_results.json"), "w"), indent=1)
shutil.rmtree(REPO, ignore_errors=True)
print(R["gpu_seconds_total"], "GPU seconds", flush=True)
