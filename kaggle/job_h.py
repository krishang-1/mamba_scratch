"""Job H: the Amendment 2b fallback (scripts/amendment_runs.py e1_tf_b64 --lr 2e-4): one transformer seed 1, batch 64, 50K steps, on one GPU.

Results: /kaggle/working/job_h_results.json and /kaggle/working/amend2/<run>/ . Self-imposed limit: 30 minutes.
"""
import base64, io, json, os, shutil, subprocess, sys, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
OUT = os.path.join(WORK, "amend2")
R = {"lanes": {}}

z = zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)))
shutil.rmtree(REPO, ignore_errors=True)
z.extractall(REPO)
os.chdir(REPO)
try:
    import torch
    R["environment"] = {"python": sys.version.split()[0], "torch": torch.__version__, "gpu_count": torch.cuda.device_count(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    import triton
    R["environment"]["triton"] = triton.__version__
except BaseException as e:
    R["environment_error"] = f"{type(e).__name__}: {e}"
print(R, flush=True)

LANES = {0: ["e1_tf_b64 --lr 2e-4"]}


def lane(gpu, runs):
    cmd = " && ".join(f'"{sys.executable}" scripts/amendment_runs.py {r} --out "{OUT}" --device cuda:0' for r in runs)
    return subprocess.Popen(cmd, shell=True, cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": REPO},
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


procs = {g: (lane(g, rs), time.time()) for g, rs in LANES.items()}
for g, (p, t) in procs.items():
    try:
        out, _ = p.communicate(timeout=max(60, 30 * 60 - (time.time() - T0)))
        R["lanes"][g] = {"runs": LANES[g], "returncode": p.returncode, "tail": out[-3000:], "seconds": round(time.time() - t, 1)}
    except subprocess.TimeoutExpired:
        p.kill()
        R["lanes"][g] = {"runs": LANES[g], "returncode": "timeout", "seconds": round(time.time() - t, 1)}
    print("lane", g, json.dumps(R["lanes"][g])[:1500], flush=True)
R["total_seconds"] = round(time.time() - T0, 1)
json.dump(R, open(os.path.join(WORK, "job_h_results.json"), "w"), indent=1)
print("TOTAL", R["total_seconds"], "s")
