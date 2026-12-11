"""Job I: the E1 and E2a runs of EXPERIMENTS.md Amendment 3 (scripts/run_experiment.py), both GPUs in parallel.

E1: 2 models x 2 lr x 3 seeds, batch 64, 50K steps, then the length evaluation.   E2a: 2 models x 3 seeds, 40K steps.
Two lanes (one per GPU) take runs from one seed-major queue (a run is claimed by creating a directory). Budget rule of Amendment 3 d: before claiming a run, if the projected total (GPU seconds used + remaining time of runs in progress +
estimates of all runs not yet started, scaled by actual/estimated so far) exceeds 4.2 GPU-h, no more runs are started. Re-run safe: finished runs are skipped.
Results: /kaggle/working/job_i_results.json and /kaggle/working/runs/<run>/ .
"""
import base64, io, json, os, shutil, subprocess, sys, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
OUT = os.path.join(WORK, "runs")
CLAIMS = os.path.join(WORK, "claims")
BUDGET_S = float(os.environ.get("JOB_I_BUDGET_S", 4.2 * 3600))      # the env overrides are for the local dry run of this logic only
DRY = os.environ.get("JOB_I_DRYRUN")

if not DRY:
    z = zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)))
    shutil.rmtree(REPO, ignore_errors=True)
    z.extractall(REPO)
os.makedirs(REPO, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
os.makedirs(CLAIMS, exist_ok=True)
R = {"runs": {}, "lanes": {}}
try:
    import torch
    R["environment"] = {"python": sys.version.split()[0], "torch": torch.__version__, "gpu_count": torch.cuda.device_count(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    import triton
    R["environment"]["triton"] = triton.__version__
except BaseException as e:
    R["environment_error"] = f"{type(e).__name__}: {e}"
print(R, flush=True)

# (name, args, estimated seconds from the measured step times: e1 mamba 13.4 ms/step, e1 transformer 10.2, e2a mamba 25.7, e2a transformer 18.9; plus evaluation)
QUEUE = []
for seed in (0, 1, 2):
    for lr in ("2e-4", "1e-3"):
        QUEUE.append((f"e1_mamba_lr{lr}_s{seed}", f"e1 --model mamba --lr {lr} --seed {seed}", 730))
    for lr in ("2e-4", "1e-3"):
        QUEUE.append((f"e1_transformer_lr{lr}_s{seed}", f"e1 --model transformer --lr {lr} --seed {seed}", 630))
    QUEUE.append((f"e2a_mamba_s{seed}", f"e2a --model mamba --seed {seed}", 1056))
    QUEUE.append((f"e2a_transformer_s{seed}", f"e2a --model transformer --seed {seed}", 786))


def lane_file(g):
    return os.path.join(WORK, f"lane{g}.json")


def read_lane(g):
    try:
        return json.load(open(lane_file(g)))
    except (OSError, ValueError):
        return {"done_s": 0.0, "current": None}


EST = {n: e for n, _, e in QUEUE}


def projected():
    """GPU seconds used so far + remaining time of runs in progress + estimates of every run not yet claimed, the estimates scaled by
    (actual / estimated) over the runs finished so far (at least 1 if the runs are slower than estimated; 1 if none finished yet)."""
    done = in_progress = 0.0
    for g in (0, 1):
        s = read_lane(g)
        done += s["done_s"]
        if s["current"]:
            in_progress += max(0.0, s["current"]["est"] - (time.time() - s["current"]["start"]))
    finished = [n for n in EST if os.path.exists(os.path.join(OUT, n, "summary.json"))]
    est_done = sum(EST[n] for n in finished)
    ratio = max(1.0, done / est_done) if est_done and not DRY else 1.0
    unclaimed = sum(e for n, e in EST.items() if not os.path.exists(os.path.join(CLAIMS, n)))
    return done + in_progress + ratio * unclaimed


def lane(g):
    done = 0.0
    log = []
    for name, args, est in QUEUE:
        if os.path.exists(os.path.join(OUT, name, "summary.json")):
            continue
        if projected() > BUDGET_S:
            log.append({"run": name, "skipped": "budget rule"})
            continue
        try:
            os.mkdir(os.path.join(CLAIMS, name))
        except FileExistsError:
            continue
        t = time.time()
        json.dump({"done_s": done, "current": {"est": est, "start": t}}, open(lane_file(g), "w"))
        cmd = f'"{sys.executable}" scripts/run_experiment.py {args} --out "{OUT}" --device cuda:0'
        if DRY:
            cmd = f'"{sys.executable}" -c "import os,time,json; time.sleep(0.2); d=r\'{OUT}/{name}\'; os.makedirs(d, exist_ok=True); open(d+\'/summary.json\',\'w\').write(\'{{}}\')"'
        try:
            r = subprocess.run(cmd, shell=True, cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": REPO},
                               capture_output=True, text=True, timeout=45 * 60)
            rc, tail = r.returncode, (r.stdout + r.stderr)[-600:]
        except subprocess.TimeoutExpired:
            rc, tail = "timeout", ""
        except Exception as e:                      # keep the lane alive; the failure is recorded
            rc, tail = "error", f"{type(e).__name__}: {e}"
        dt = time.time() - t
        done += dt
        json.dump({"done_s": done, "current": None}, open(lane_file(g), "w"))
        log.append({"run": name, "gpu": g, "returncode": rc, "seconds": round(dt, 1), "tail": tail if rc != 0 else ""})
        print(name, rc, round(dt, 1), "s; lane", g, "done", round(done), "s", flush=True)
    return log


if __name__ == "__main__":
    import threading
    logs = {}
    ths = []
    for g in ((0, 1) if R.get("environment", {}).get("gpu_count", 0) >= 2 else (0,)):
        th = threading.Thread(target=lambda g=g: logs.__setitem__(g, lane(g)))
        th.start()
        ths.append(th)
    for th in ths:
        th.join()
    R["lanes"] = {str(g): l for g, l in logs.items()}
    R["gpu_seconds_total"] = round(sum(read_lane(g)["done_s"] for g in (0, 1)), 1)
    R["total_seconds"] = round(time.time() - T0, 1)
    R["finished_runs"] = sorted(n for n, _, _ in QUEUE if os.path.exists(os.path.join(OUT, n, "summary.json")))
    R["not_run"] = [n for n, _, _ in QUEUE if n not in R["finished_runs"]]
    json.dump(R, open(os.path.join(WORK, "job_i_results.json"), "w"), indent=1)
    print("TOTAL", R["total_seconds"], "s; GPU seconds", R["gpu_seconds_total"], "; not run:", R["not_run"], flush=True)
