"""Job L / Job M: E3 under EXPERIMENTS.md Amendment 7. One script; build_job.py prepends PART = "arm" (job l) or PART = "grid" (job m).

arm  (job l): the all-fixed arm of C2: Selective Copying L=512, 40,000 steps, Mamba with selective delta, B and C all off, seeds 0, 1, 2 (scripts/run_experiment.py e2a --variant allfixed).
              Seeds 0 and 1 run first, in parallel; if either is numerically failed (scripts/run_health.py: non-finite parameters, loss scale below 1 at any logged point, or no
              summary) seed 2 is not started. Budget 1.2 GPU-h (the user's approval).
grid (job m): option A: induction heads at L=256, 25,000 steps, lr 1e-3, Mamba, 10 variants x seeds 0, 1, 2 (scripts/run_experiment.py e3ih). The first two runs are the default and
              the all-fixed variant, seed 0; if either is numerically failed nothing else starts. Budget BUDGET_S. Needs GRID_APPROVED = True, set by hand only after the user has
              said "quota ok".
Before a run is started, if the projected total (GPU seconds used + remaining time of runs in progress + estimates of the runs not yet started, scaled by actual / estimated over
the finished runs, at least 1) exceeds the budget, no more runs are started. Later numerical failures do not stop the job; they are reported per run.
Results: /kaggle/working/job_e3_<PART>_results.json and /kaggle/working/runs/<run>/ .
"""
import base64, io, json, os, shutil, subprocess, sys, threading, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
OUT = os.path.join(WORK, "runs")
try:
    PART
except NameError:                                  # the local dry run imports this file without the line build_job.py prepends
    PART = os.environ.get("JOB_E3_PART", "arm")
assert PART in ("arm", "grid")
ARM_APPROVED = True          # set by hand 2026-12-15: the user approved the all-fixed arm up to 1.2 GPU-h (Amendment 7)
GRID_APPROVED = True         # set by hand 2026-12-15: the user replied "quota ok" (28.06 h remaining) and approved option A up to 3.6 GPU-h after job l ran healthy (Amendment 7)
BUDGET_S = float(os.environ.get("JOB_E3_BUDGET_S", (1.2 if PART == "arm" else 3.6) * 3600))      # the env overrides are for the local dry run of this logic only
DRY = os.environ.get("JOB_E3_DRYRUN")                # "fake": no training, fake summaries; "cpu": tiny real runs on the CPU
FAKE_FAIL = set(filter(None, os.environ.get("JOB_E3_FAKE_FAIL", "").split(",")))

if not DRY and not (ARM_APPROVED if PART == "arm" else GRID_APPROVED):
    raise SystemExit(f"E3 part {PART!r} is not approved: set its flag by hand only after the user has approved it and its cost")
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

# (name, run_experiment.py arguments, estimated seconds). Measured in Job J (EXPERIMENTS.md Amendment 7a): 29.34 ms per step at the E2a shape = 1,173.5 s per 40,000-step run; 15.04 ms per
# step at the E1 shape + 9 s of evaluation = 385 s per 25,000-step run. The ablated variants were not timed; the default's time is used for all of them.
VARIANTS = ["default", "allfixed", "nodelta", "noB", "noC", "noconv", "n1", "n4", "narrow", "zoh"]
if PART == "arm":
    EST = 1174
    ALL = [(f"e2a_mamba_allfixed_lr0.001_s{s}", f"e2a --model mamba --variant allfixed --seed {s}", EST) for s in (0, 1, 2)]
    FIRST, REST = ALL[:2], ALL[2:]
else:
    EST = 385
    run = lambda v, s: (f"e3ih_mamba_{v}_lr0.001_s{s}", f"e3ih --model mamba --variant {v} --seed {s}", EST)
    FIRST = [run("default", 0), run("allfixed", 0)]
    REST = [run(v, s) for s in (0, 1, 2) for v in VARIANTS if (v, s) not in (("default", 0), ("allfixed", 0))]


LOCK = threading.Lock()
STATE = {"done_s": 0.0, "running": {}, "finished": {}, "unclaimed": {n: est for n, _, est in REST}, "est": {n: est for n, _, est in FIRST + REST}}


def projected():
    """Call with LOCK held."""
    now = time.time()
    in_progress = sum(max(0.0, est - (now - t)) for t, est in STATE["running"].values())
    est_done = sum(STATE["est"][n] for n in STATE["finished"])
    ratio = max(1.0, sum(STATE["finished"].values()) / est_done) if est_done and not DRY else 1.0
    return STATE["done_s"] + in_progress + ratio * sum(STATE["unclaimed"].values())


def command(name, args, g):
    if DRY == "fake":
        bad = name in FAKE_FAIL
        body = ("import os,json; d=r'%s/%s'; os.makedirs(d, exist_ok=True); "
                "open(d+'/metrics.jsonl','w').write(json.dumps({'step':100,'loss':0.5,'grad_norm':1.0,'loss_scale':%s})+'\\n'); "
                "open(d+'/summary.json','w').write(json.dumps({'token_acc':1.0,'seq_acc':1.0,'script_seconds':1.0,'steps':100}))" % (OUT, name, "0.25" if bad else "65536.0"))
        return f'"{sys.executable}" -c "{body}"'
    extra = " --device cpu --scan fast --steps 3 --lengths 256" if DRY == "cpu" else " --device cuda:0"
    return f'"{sys.executable}" scripts/run_experiment.py {args} --out "{OUT}"{extra}'


def run_one(g, name, args, est):
    with LOCK:
        STATE["unclaimed"].pop(name, None)
        t = time.time()
        STATE["running"][name] = (t, est)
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
                if budget_rule and projected() > BUDGET_S:
                    log.append({"run": name, "skipped": "budget rule", "projected_s": round(projected())})
                    queue.clear()
                    return
                queue.pop(0)
            log.append(run_one(g, name, args, est))
    ths = [threading.Thread(target=lane, args=(g,)) for g in gpus]
    [t.start() for t in ths]
    [t.join() for t in ths]
    return log


if __name__ == "__main__":
    gpus = [0, 1] if R.get("environment", {}).get("gpu_count", 0) >= 2 else [0]
    first_log = lanes(gpus, list(FIRST), budget_rule=False)       # the first two run in parallel whatever the projection says (they are what the gate looks at)
    gate = {n: health_of(n) for n, _, _ in FIRST}
    R["part"] = PART
    R["gate"] = gate
    R["lanes"] = {"first": first_log}
    if any(v["failed"] for v in gate.values()):
        R["stopped"] = "numerical failure in the first two runs (Amendment 7): no further run started: " + ", ".join(n for n, v in gate.items() if v["failed"])
        print(R["stopped"], flush=True)
        R["lanes"]["rest"] = []
    else:
        R["lanes"]["rest"] = lanes(gpus, list(REST))
    all_names = [n for n, _, _ in FIRST + REST]
    R["health"] = {n: health_of(n) for n in all_names if os.path.exists(os.path.join(OUT, n))}
    R["gpu_seconds_total"] = round(STATE["done_s"], 1)
    R["total_seconds"] = round(time.time() - T0, 1)
    R["finished_runs"] = sorted(n for n in all_names if os.path.exists(os.path.join(OUT, n, "summary.json")))
    R["not_run"] = [n for n in all_names if n not in R["finished_runs"]]
    json.dump(R, open(os.path.join(WORK, f"job_e3_{PART}_results.json"), "w"), indent=1)
    print("TOTAL", R["total_seconds"], "s; GPU seconds", R["gpu_seconds_total"], "; not run:", R["not_run"], flush=True)
