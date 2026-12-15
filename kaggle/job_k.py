"""Job K: E4 (MQAR-style task) with the B14 fix, the health rule, the headroom log and a budget cap (Amendments 6 and 6b).

RELAUNCH (Amendment 6b): the first launch ran the two gate runs (Mamba p32 s0 and p16 s0, both healthy) and then stopped on its budget rule, because the projection with the measured
595 s per Mamba run passed 2.8 GPU-h. Those two runs are REUSED (identical code and config) and are not repeated: this session runs the other 22, with the total cap of 3.6 GPU-h
minus the 1,191.8 GPU-s already spent. No gate is repeated (it was passed); a later numerical failure is reported per run.

24 runs: pairs in {4, 8, 16, 32} x {mamba, transformer} x seeds {0, 1, 2}, L=256, 30,000 steps each (scripts/run_experiment.py e4), two GPUs.
Gate (as in Job J): the first two runs, Mamba with 32 pairs and Mamba with 16 pairs, seed 0, run in parallel; if either is numerically failed (scripts/run_health.py:
non-finite parameters, loss scale below 1 at any logged point, or no summary) NOTHING else is started. Otherwise the other 22 runs follow seed by seed under the budget
rule: before a run is started, if the projected total (GPU seconds used + remaining time of runs in progress + the estimate of the run about to start; Amendment 6c) exceeds BUDGET_S, no more runs are started. Later numerical failures do not stop the job; they are reported per run.
The job does nothing unless AMENDMENT_6_APPROVED is set to True by hand after the user has approved the amendment and its GPU cost (about 2.5 GPU-h, over the 2 GPU-h line).
Results: /kaggle/working/job_k_results.json and /kaggle/working/runs/<run>/ .
"""
import base64, io, json, os, shutil, subprocess, sys, threading, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
OUT = os.path.join(WORK, "runs")
AMENDMENT_6_APPROVED = True        # set by hand 2026-12-15: approved up to 2.8 GPU-h, raised to 3.6 GPU-h in total by the user for the relaunch (Amendment 6b), then to 3.9 GPU-h (Amendment 6c operational note)
SPENT_S = 1191.8 + 952.0          # script timers of the 4 reused runs: the two gate runs (first launch, 1,191.8 s) and two transformer runs (second launch, 2 x 476.0 s)
BUDGET_S = float(os.environ.get("JOB_K_BUDGET_S", 3.9 * 3600 - SPENT_S))      # the env overrides are for the local dry run of this logic only
DRY = os.environ.get("JOB_K_DRYRUN")                                 # "fake": no training, fake summaries; "cpu": tiny real runs on the CPU
FAKE_FAIL = set(filter(None, os.environ.get("JOB_K_FAKE_FAIL", "").split(",")))

if not DRY and not AMENDMENT_6_APPROVED:
    raise SystemExit("Amendment 6 (E4) is not approved: set AMENDMENT_6_APPROVED = True only after the user has approved it and its cost")
if not DRY:
    z = zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD)))
    shutil.rmtree(REPO, ignore_errors=True)
    z.extractall(REPO)
os.makedirs(REPO, exist_ok=True)
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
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

# (name, run_experiment.py arguments, estimated seconds). Measured step times (EXPERIMENTS.md table, MQAR L=256 64 x 256): Mamba 12.6 ms x 1.12 (the fix; 1.116 measured in Job J) = 14.1 ms, transformer
# 9.9 ms; 30,000 steps = 423 s and 297 s. The first launch MEASURED 595 s for Mamba (594.1 and 588.1 s at 32 and 16 pairs): the table was 32% low. Mamba: 595 s (measured, 2 runs).
# Transformer: measured 476.0 s twice in the second launch (the 400 s assumed there was 16% low).
MAMBA_EST, TRANSFORMER_EST = 595, 476        # both measured now (Mamba 594.1, 588.1 s; transformer 2 x 476.0 s)


def run(model, pairs, seed):
    return (f"e4_{model}_p{pairs}_lr0.001_s{seed}", f"e4 --model {model} --pairs {pairs} --seed {seed}", MAMBA_EST if model == "mamba" else TRANSFORMER_EST)


REUSED = [run("mamba", 32, 0), run("mamba", 16, 0), run("transformer", 32, 0), run("transformer", 16, 0)]      # from the earlier launches (Amendments 6b, 6c)
FIRST = []
REST = [run(m, p, s) for s in (0, 1, 2) for p in (32, 16, 8, 4) for m in ("mamba", "transformer") if (m, p, s) not in [(r[0].split("_")[1], int(r[0].split("_")[2][1:]), 0) for r in REUSED]]


LOCK = threading.Lock()
STATE = {"done_s": 0.0, "running": {}, "finished": {}, "unclaimed": {n: est for n, _, est in REST}, "est": {n: est for n, _, est in FIRST + REST}}


def projected(next_est):
    """Amendment 6c: GPU seconds used + remaining time of the runs in progress + the estimate of the run about to start. Call with LOCK held.
    (The earlier rule scaled all remaining estimates by actual / estimated; with the cap this close to the cost it stopped the job too early, twice.)"""
    now = time.time()
    in_progress = sum(max(0.0, est - (now - t)) for t, est in STATE["running"].values())
    return STATE["done_s"] + in_progress + next_est


def command(name, args, g):
    if DRY == "fake":
        bad = name in FAKE_FAIL
        body = ("import os,json; d=r'%s/%s'; os.makedirs(d, exist_ok=True); "
                "open(d+'/metrics.jsonl','w').write(json.dumps({'step':100,'loss':0.5,'grad_norm':1.0,'loss_scale':%s})+'\\n'); "
                "open(d+'/summary.json','w').write(json.dumps({'token_acc':1.0,'seq_acc':1.0,'script_seconds':1.0,'steps':100}))" % (OUT, name, "0.25" if bad else "65536.0"))
        return f'"{sys.executable}" -c "{body}"'
    extra = " --device cpu --scan fast --steps 3 --lengths 256" if DRY == "cpu" else f" --device cuda:0"
    return f'"{sys.executable}" scripts/run_experiment.py {args} --out "{OUT}"{extra}'


def run_one(g, name, args, est):
    with LOCK:
        t = STATE["running"][name][0]            # registered by lane() in the same critical section as the budget check
    try:
        r = subprocess.run(command(name, args, g), shell=True, cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": REPO},
                           capture_output=True, text=True, timeout=45 * 60)
        rc, tail = r.returncode, (r.stdout + r.stderr)[-800:]
    except subprocess.TimeoutExpired:
        rc, tail = "timeout", ""
    except Exception as e:
        rc, tail = "error", f"{type(e).__name__}: {e}"
    dt = time.time() - t
    with LOCK:
        STATE["running"].pop(name, None)
        STATE["done_s"] += dt
        STATE["finished"][name] = dt
    rec = {"run": name, "gpu": g, "returncode": rc, "seconds": round(dt, 1), "tail": tail if rc != 0 else ""}
    print(name, rc, round(dt, 1), "s", flush=True)
    return rec


def health_of(name):
    """The rule of Amendment 4a for one run. A run without summary.json (crash, timeout) is failed."""
    import run_health as rh
    d = os.path.join(OUT, name)
    if not os.path.exists(os.path.join(d, "summary.json")) or not os.path.exists(os.path.join(d, "metrics.jsonl")):
        return {"failed": True, "reasons": ["no summary.json: crashed or timed out"]}
    h = rh.trace_health([json.loads(line) for line in open(os.path.join(d, "metrics.jsonl"))])
    finite = None
    if os.path.exists(os.path.join(d, "ckpt.pt")):
        ck = torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu", weights_only=False)
        finite = all(torch.isfinite(v).all().item() for v in ck["model"].values())
    h["params_all_finite"] = finite
    failed = rh.numerically_failed(finite, h["min_loss_scale"])
    return {"failed": failed, "reasons": rh.reasons(h), "min_loss_scale": h["min_loss_scale"], "params_all_finite": finite, "stopped_at_step": h["stopped_at_step"],
            "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"], "max_fp16_tensor": h["max_fp16_tensor"]}


def lanes(gpus, queue, budget_rule=True):
    log = []

    def lane(g):
        while True:
            with LOCK:
                if not queue:
                    return
                name, args, est = queue[0]
                if budget_rule and projected(est) > BUDGET_S:
                    log.append({"run": name, "skipped": "budget rule", "projected_s": round(projected(est))})
                    queue.clear()
                    return
                queue.pop(0)
                STATE["unclaimed"].pop(name, None)
                STATE["running"][name] = (time.time(), est)       # in progress from the moment it is claimed, so the other lane's budget check counts it
            log.append(run_one(g, name, args, est))
    ths = [threading.Thread(target=lane, args=(g,)) for g in gpus]
    [t.start() for t in ths]
    [t.join() for t in ths]
    return log


if __name__ == "__main__":
    gpus = [0, 1] if R.get("environment", {}).get("gpu_count", 0) >= 2 else [0]
    first_log = []                                                  # the gate of Amendment 6c was passed in the first launch (both runs healthy); nothing to repeat
    gate = {n: health_of(n) for n, _, _ in FIRST}
    R["gate"] = gate
    R["lanes"] = {"first": first_log}
    if any(v["failed"] for v in gate.values()):
        R["stopped"] = "numerical failure in the first two runs (Amendment 6): no further run started: " + ", ".join(n for n, v in gate.items() if v["failed"])
        print(R["stopped"], flush=True)
        R["lanes"]["rest"] = []
    else:
        R["lanes"]["rest"] = lanes(gpus, list(REST))
    all_names = [n for n, _, _ in REST]            # the two reused runs are not in this session's output
    R["health"] = {n: health_of(n) for n in all_names if os.path.exists(os.path.join(OUT, n))}
    R["gpu_seconds_total"] = round(STATE["done_s"], 1)
    R["total_seconds"] = round(time.time() - T0, 1)
    R["finished_runs"] = sorted(n for n in all_names if os.path.exists(os.path.join(OUT, n, "summary.json")))
    R["not_run"] = [n for n in all_names if n not in R["finished_runs"]]
    json.dump(R, open(os.path.join(WORK, "job_k_results.json"), "w"), indent=1)
    print("TOTAL", R["total_seconds"], "s; GPU seconds", R["gpu_seconds_total"], "; not run:", R["not_run"], flush=True)
