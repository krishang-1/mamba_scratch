"""Job P (Amendment 16): kernel tuning on the T4. Sweep BD x warps (scripts/tune_kernel.py), then run the full GPU kernel test file
(tests/test_ssm_kernel.py) with each candidate in order, stopping at the first one that passes every test. The default is changed only later, by a
commit, if a candidate passed here (Amendment 16b). A candidate is not tested if the seconds used + 1.1 x 130 s (job B's kernel test time) exceed CAP_S.
Second session (operational note 16e): RETEST names the one config to test again with both GPUs visible; the sweep is not repeated.
Results: /kaggle/working/job_p_results.json and /kaggle/working/tune_kernel.json .
"""
import base64, io, json, os, re, shutil, subprocess, sys, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
CAP_S = 903                   # Amendment 16d cap 1,100 s minus 196.9 s spent by the first session (operational note 16e)
TEST_EST_S = 130              # job B: tests/test_ssm_kernel.py took 129.6 s on a T4
MIN_PASSED = 154              # job B: 153 passed, 1 skipped (154 tests); 155 tests now, of which only the CPU error-path test skips on a GPU machine
RETEST = "64x4"               # 16e: the first session tested with one GPU visible, so the two-GPU test skipped; test this config again, sweep not repeated
APPROVED = True               # Amendment 16: approved by the user 2026-12-18 up to 0.4 GPU-h; committed with the amendment, before the run

if not APPROVED:
    raise SystemExit("Amendment 16 is not approved")
shutil.rmtree(REPO, ignore_errors=True)
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)        # PAYLOAD is prepended by kaggle/build_job.py
env = {**os.environ, "PYTHONPATH": REPO, "CUDA_VISIBLE_DEVICES": "0"}
for k in ("MAMBA_KERNEL_BD", "MAMBA_KERNEL_WARPS16"):
    env.pop(k, None)
test_env = {k: v for k, v in env.items() if k != "CUDA_VISIBLE_DEVICES"}   # the kernel tests see both GPUs (test_other_cuda_device_than_current)
R = {"tests": []}
r = subprocess.run([sys.executable, "-c", "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name(0), torch.cuda.device_count())"], capture_output=True, text=True, env=test_env)
R["environment"] = (r.stdout + r.stderr).strip()[-300:]
if RETEST:
    cands = [RETEST]
else:
    r = subprocess.run([sys.executable, "scripts/tune_kernel.py", os.path.join(WORK, "tune_kernel.json")], cwd=REPO, capture_output=True, text=True, env=env)
    R["sweep_returncode"], R["sweep_tail"] = r.returncode, (r.stdout + r.stderr)[-3000:]
    R["sweep_seconds"] = round(time.time() - T0, 1)
    cands = json.load(open(os.path.join(WORK, "tune_kernel.json")))["candidates"] if r.returncode == 0 else []
R["candidates"] = cands
for cfg in cands:
    used = time.time() - T0
    if used + 1.1 * TEST_EST_S > CAP_S:
        R["tests"].append({"config": cfg, "skipped": "budget rule", "used_s": round(used, 1)})
        continue
    bd, w = cfg.split("x")
    t = time.time()
    r = subprocess.run([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "tests/test_ssm_kernel.py"], cwd=REPO, capture_output=True, text=True,
                       env={**test_env, "MAMBA_KERNEL_BD": bd, "MAMBA_KERNEL_WARPS16": w})
    summary = [line for line in (r.stdout + r.stderr).splitlines() if " passed" in line or " failed" in line or " error" in line][-1:]
    R["tests"].append({"config": cfg, "returncode": r.returncode, "summary": summary, "seconds": round(time.time() - t, 1), "tail": (r.stdout + r.stderr)[-1500:] if r.returncode else ""})
    print(R["tests"][-1], flush=True)
    n_passed = int(m.group(1)) if summary and (m := re.search(r"(\d+) passed", summary[0])) else 0
    R["tests"][-1]["n_passed"] = n_passed
    if r.returncode == 0 and n_passed >= MIN_PASSED:
        R["passed_config"] = cfg
        break
R["total_seconds"] = round(time.time() - T0, 1)
json.dump(R, open(os.path.join(WORK, "job_p_results.json"), "w"), indent=1)
print("TOTAL", R["total_seconds"], "passed:", R.get("passed_config"), flush=True)
