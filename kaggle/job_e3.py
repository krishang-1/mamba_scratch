"""Jobs L, M, N, O, Q, R, S. One script; build_job.py prepends PART = "arm" (job l), "grid" (job m), "mqar" (job n), "c9" (job o), "e1x3" (job q), "zmqar" (job r) or "zmqar2" (job s).

arm  (job l): the all-fixed arm of C2: Selective Copying L=512, 40,000 steps, Mamba with selective delta, B and C all off, seeds 0, 1, 2 (scripts/run_experiment.py e2a --variant allfixed).
              Seeds 0 and 1 run first, in parallel; if either is numerically failed (scripts/run_health.py: non-finite parameters, loss scale below 1 at any logged point, or no
              summary) seed 2 is not started. Budget 1.2 GPU-h (the user's approval).
grid (job m): option A: induction heads at L=256, 25,000 steps, lr 1e-3, Mamba, 10 variants x seeds 0, 1, 2 (scripts/run_experiment.py e3ih). The first two runs are the default and
              the all-fixed variant, seed 0; if either is numerically failed nothing else starts. Budget BUDGET_S. Needs GRID_APPROVED = True, set by hand only after the user has
              said "quota ok".
mqar (job n): Amendment 13, E4 diagnostic pilot (not a test of C6): MQAR-style task, 4 and 8 pairs, Mamba and transformer, lr {3e-4, 1e-3, 3e-3}, seed 3, 6,000 steps
              (scripts/run_experiment.py e4 --steps 6000). No gate; a numerical failure is reported per run.
c9   (job o): Amendment 14, the pre-registered test of C9: induction heads trained exactly as option A (e3ih), arms default and nodelta, seeds 3 to 7, each run then evaluated
              at L = 256, 1024, 4096, 16384 as E1 (--len-eval). Gate as option A: the default and nodelta runs of seed 3 first; if either is numerically failed nothing else starts.
e1x3 (job q): Amendment 15, exploratory: E1 Mamba at lr 1e-3 (the lr C1's rule picked), seeds 0, 1, 2, 150,000 steps (3 x E1), batch 64, the length evaluation of E1
              (scripts/run_experiment.py e1 --steps 150000). No gate; a numerical failure is reported per run.
zmqar (job r): Amendment 17, E4 in the Zoology query format (scripts/run_experiment.py e4z): 4 and 16 pairs, Mamba and transformer, seeds 0, 1, 2, 30,000 steps, the rest as
              Amendment 6a. Gate: Mamba 16 pairs and Mamba 4 pairs, seed 0, first; if either is numerically failed nothing else starts. Cap 7,200 s (the user's 2.0 GPU-h).
zmqar2 (job s): Amendment 18, completion of Amendment 17: the two runs job r's budget rule skipped (4 pairs, seed 2, Mamba then transformer), settings and code as job r,
              in series on one GPU, no gate, cap 1,800 s (the user's 0.5 GPU-h); the budget rule of Amendment 18 (scripts/budget_rule.py); the kernel launch setting is recorded.
mqar, c9, e1x3 and zmqar use the budget rule of Amendment 9: a run does not start if the GPU seconds used + 1.1 x the remaining time of the runs in progress + 1.1 x its own estimate exceed BUDGET_S.
arm and grid (as they ran): before a run is started, if the projected total (GPU seconds used + remaining time of runs in progress + estimates of the runs not yet started, scaled by actual / estimated over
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
assert PART in ("arm", "grid", "mqar", "c9", "e1x3", "zmqar", "zmqar2")
ARM_APPROVED = True          # set by hand 2026-12-15: the user approved the all-fixed arm up to 1.2 GPU-h (Amendment 7)
GRID_APPROVED = True         # set by hand 2026-12-15: the user replied "quota ok" (28.06 h remaining) and approved option A up to 3.6 GPU-h after job l ran healthy (Amendment 7)
MQAR_APPROVED = True         # Amendment 13: approved by the user 2026-12-17 up to 0.6 GPU-h; this flag is committed with the amendment, before the run
C9_APPROVED = True           # Amendment 14: approved by the user 2026-12-17 up to 1.5 GPU-h; this flag is committed with the amendment, before the run
E1X3_APPROVED = True         # Amendment 15: approved by the user 2026-12-18 up to 2.4 GPU-h; this flag is committed with the amendment, before the run
ZMQAR_APPROVED = True        # Amendment 17: approved by the user 2026-12-18 up to 2.0 GPU-h; this flag is committed with the amendment, before the run
ZMQAR2_APPROVED = True       # Amendment 18: approved by the user 2026-12-19 up to 0.5 GPU-h; this flag is committed with the amendment, before the run
MARGIN = 1.1                 # Amendment 9
CAPS = {"arm": 1.2 * 3600, "grid": 3.6 * 3600, "mqar": 1958, "c9": 4406, "e1x3": 7634, "zmqar": 7200, "zmqar2": 1800}     # mqar, c9, e1x3: 1.1 x the estimates of Amendments 13d, 14f, 15d
RUN_TIMEOUT_S = 3 * 3600 if PART == "e1x3" else 45 * 60
BUDGET_S = float(os.environ.get("JOB_E3_BUDGET_S", CAPS[PART]))      # the env overrides are for the local dry run of this logic only
DRY = os.environ.get("JOB_E3_DRYRUN")                # "fake": no training, fake summaries; "cpu": tiny real runs on the CPU
FAKE_FAIL = set(filter(None, os.environ.get("JOB_E3_FAKE_FAIL", "").split(",")))

if not DRY and not {"arm": ARM_APPROVED, "grid": GRID_APPROVED, "mqar": MQAR_APPROVED, "c9": C9_APPROVED, "e1x3": E1X3_APPROVED, "zmqar": ZMQAR_APPROVED, "zmqar2": ZMQAR2_APPROVED}[PART]:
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
elif PART == "grid":
    EST = 385
    run = lambda v, s: (f"e3ih_mamba_{v}_lr0.001_s{s}", f"e3ih --model mamba --variant {v} --seed {s}", EST)
    FIRST = [run("default", 0), run("allfixed", 0)]
    REST = [run(v, s) for s in (0, 1, 2) for v in VARIANTS if (v, s) not in (("default", 0), ("allfixed", 0))]
elif PART == "mqar":
    # Amendment 13d: measured in Job K at 30,000 steps: Mamba 21.1 ms per step, transformer 18.9 ms, plus about 20 s per run (start-up, evaluation, process)
    EST = {"mamba": round(6000 * 0.0211 + 20), "transformer": round(6000 * 0.0189 + 20)}
    run = lambda m, p, lr: (f"e4_{m}_p{p}_lr{lr:g}_s3", f"e4 --model {m} --pairs {p} --seed 3 --lr {lr} --steps 6000", EST[m])
    FIRST = []
    REST = [run(m, p, lr) for p in (4, 8) for lr in (3e-4, 1e-3, 3e-3) for m in ("transformer", "mamba")]
elif PART == "e1x3":
    # Amendment 15d: Job J measured 761 s per 50,000-step E1 Mamba run (15.04 ms per step including the periodic evaluations, 9 s of length evaluation): 3 x 752 + 9 + 15 s start-up
    run = lambda s: (f"e1_mamba_lr0.001_s{s}", f"e1 --model mamba --lr 1e-3 --seed {s} --steps 150000", 2280)
    FIRST = []
    REST = [run(s) for s in (0, 1, 2)]
elif PART == "zmqar":
    # Amendment 17d: Job K's first-launch measurements at the same shapes, 30,000 steps: Mamba 595 s, transformer 476 s (the Zoology format is assumed to cost the same)
    EST = {"mamba": 595, "transformer": 476}
    run = lambda m, p, s: (f"e4z_{m}_p{p}_lr0.001_s{s}", f"e4z --model {m} --pairs {p} --seed {s}", EST[m])
    FIRST = [run("mamba", 16, 0), run("mamba", 4, 0)]
    REST = [run(m, p, s) for s in (0, 1, 2) for p in (16, 4) for m in ("mamba", "transformer") if (m, p, s) not in (("mamba", 16, 0), ("mamba", 4, 0))]
elif PART == "zmqar2":
    # Amendment 18: estimates are the latest measured times at this shape, job r at 4 pairs (Mamba 745.9 and 746.3 s, transformer 647.5 and 656.1 s): the larger of each
    EST = {"mamba": 746, "transformer": 656}
    run = lambda m: (f"e4z_{m}_p4_lr0.001_s2", f"e4z --model {m} --pairs 4 --seed 2", EST[m])
    FIRST = []
    REST = [run("mamba"), run("transformer")]
else:
    # Amendment 14d: measured in Job M (default 388 s, nodelta 373 s per run, 25,000 steps) + 10 s for the evaluation at four lengths (Job len: 6.6 s per model)
    EST = {"default": 398, "nodelta": 383}
    run = lambda v, s: (f"e3ih_mamba_{v}_lr0.001_s{s}", f"e3ih --model mamba --variant {v} --seed {s} --len-eval --lengths 256 1024 4096 16384", EST[v])
    FIRST = [run("default", 3), run("nodelta", 3)]
    REST = [run(v, s) for s in (4, 5, 6, 7) for v in ("default", "nodelta")]


LOCK = threading.Lock()
STATE = {"done_s": 0.0, "running": {}, "finished": {}, "unclaimed": {n: est for n, _, est in REST}, "est": {n: est for n, _, est in FIRST + REST}}


def projected(next_est):
    """Call with LOCK held."""
    now = time.time()
    if PART == "zmqar2":                                 # Amendment 18
        import budget_rule
        return budget_rule.projected(STATE["done_s"], STATE["running"].values(), next_est, now)
    if PART in ("mqar", "c9", "e1x3", "zmqar"):          # Amendment 9
        return STATE["done_s"] + sum(max(0.0, MARGIN * est - (now - t)) for t, est in STATE["running"].values()) + MARGIN * next_est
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
                           capture_output=True, text=True, timeout=RUN_TIMEOUT_S)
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
            log.append(run_one(g, name, args, est))
    ths = [threading.Thread(target=lane, args=(g,)) for g in gpus]
    [t.start() for t in ths]
    [t.join() for t in ths]
    return log


if __name__ == "__main__":
    gpus = [0, 1] if R.get("environment", {}).get("gpu_count", 0) >= 2 and PART != "zmqar2" else [0]     # zmqar2 in series: both runs fit the cap only one after the other (Amendment 18b)
    if PART == "zmqar2":                                 # the kernel launch setting these runs use (Amendment 18b); d_state is 16 in every E4 run
        import mamba.ssm_triton as st
        R["kernel_launch"] = {"env": {k: os.environ.get(k) for k in ("MAMBA_KERNEL_BD", "MAMBA_KERNEL_WARPS16")}, "bd_bn_warps_at_n16": list(st._launch_params(16))}
    first_log = lanes(gpus, list(FIRST), budget_rule=False)       # the first two run in parallel whatever the projection says (they are what the gate looks at)
    gate = {n: health_of(n) for n, _, _ in FIRST}
    R["part"] = PART
    R["gate"] = gate
    R["lanes"] = {"first": first_log}
    if any(v["failed"] for v in gate.values()):
        R["stopped"] = f"numerical failure in the first two runs (gate of Amendment {17 if PART in ('zmqar', 'zmqar2') else 7}): no further run started: " + ", ".join(n for n, v in gate.items() if v["failed"])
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
