"""Job J: EXPERIMENTS.md Amendment 4: repeat the 9 Mamba runs of E1 and E2a with the B14 fix (scripts/run_experiment.py), both GPUs.

Order (Amendment 4c): the first two runs, E1 Mamba lr 1e-3 seed 1 (GPU 0) and E2a Mamba seed 0 (GPU 1), run in parallel. When both are finished the health rule
(scripts/run_health.py: non-finite parameters at the end, or the fp16 loss scale below 1 at any logged point; a crashed or timed-out run counts as failed) is applied to
them. If either failed, NOTHING else is started and the job ends. Otherwise the other 7 runs follow seed by seed on both GPUs, with the budget rule: before a run
is started, if the projected total (GPU seconds used + remaining time of runs in progress + the estimates of the runs not yet started, scaled by actual/estimated
over the finished runs, at least 1) exceeds 2.6 GPU-h (Amendment 4d), no more runs are started.
First, a few seconds on the GPU: does torch's CUDA GradScaler also write NaN at a tiny loss scale (REPORT section 8.6, shown on the CPU)?
Results: /kaggle/working/job_j_results.json and /kaggle/working/runs/<run>/ .
"""
import base64, io, json, os, shutil, subprocess, sys, threading, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
OUT = os.path.join(WORK, "runs")
BUDGET_S = float(os.environ.get("JOB_J_BUDGET_S", 2.6 * 3600))      # the env overrides are for the local dry run of this logic only
DRY = os.environ.get("JOB_J_DRYRUN")                                 # "fake": no training, fake summaries; "cpu": tiny real runs on the CPU
FAKE_FAIL = set(filter(None, os.environ.get("JOB_J_FAKE_FAIL", "").split(",")))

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

# (name, run_experiment.py arguments, estimated seconds). Estimates: Job I script times of the same runs (E1 Mamba about 683 s, E2a Mamba about 1,059 s) times 1.15
# (the fix costs 1.12 to 1.18 per step).
E1_EST, E2A_EST = 785, 1218


def e1(lr, seed):
    return (f"e1_mamba_lr{float(lr):g}_s{seed}", f"e1 --model mamba --lr {lr} --seed {seed}", E1_EST)


def e2a(seed):
    return (f"e2a_mamba_lr0.001_s{seed}", f"e2a --model mamba --seed {seed}", E2A_EST)


FIRST = [e1("1e-3", 1), e2a(0)]
REST = [e1("2e-4", 0), e1("1e-3", 0), e1("2e-4", 1), e2a(1), e1("2e-4", 2), e1("1e-3", 2), e2a(2)]       # seed by seed; the 9 runs are 6 E1 and 3 E2a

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
    extra = " --device cpu --scan fast --steps 3 --lengths 256" if DRY == "cpu" else f" --device cuda:0"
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


def scaler_check():
    """torch's CUDA GradScaler at a tiny loss scale, on a fresh model and a random batch (the step is applied or skipped exactly as in train.py's loop)."""
    from mamba import MambaConfig, MambaLM
    from mamba.train import loss_fn
    rows = []
    for s in (1.0, 1e-30, 1e-38, 1e-40, 1e-45, 0.0):
        torch.manual_seed(0)
        model = MambaLM(MambaConfig(d_model=64, n_layer=2, vocab_size=16, scan="kernel")).cuda()
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        scaler = torch.amp.GradScaler("cuda", init_scale=s)
        x = torch.randint(1, 16, (8, 64), device="cuda")
        with torch.autocast("cuda", dtype=torch.float16):
            logits = model(x)
        scaler.scale(loss_fn(logits, x)).backward()
        scaler.unscale_(opt)
        found = sum(float(v.item()) for v in scaler._per_optimizer_states[id(opt)]["found_inf_per_device"].values())
        grads_bad = any(not torch.isfinite(p.grad).all().item() for p in model.parameters() if p.grad is not None)
        n0 = float(next(iter(opt.state.values()))["step"]) if opt.state else 0.0
        scaler.step(opt)
        ran = bool(opt.state) and float(next(iter(opt.state.values()))["step"]) > n0
        rows.append({"scale": s, "found_inf": found, "grads_nonfinite_after_unscale": grads_bad, "optimizer_step_ran": ran,
                     "params_all_finite": all(torch.isfinite(p).all().item() for p in model.parameters())})
        print(rows[-1], flush=True)
    return rows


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
    if torch.cuda.is_available() and not DRY:
        try:
            R["cuda_gradscaler_check"] = scaler_check()
        except BaseException as e:
            R["cuda_gradscaler_check_error"] = f"{type(e).__name__}: {e}"
    # phase 1: the two runs that failed earliest in Job I
    first_log = lanes(gpus, list(FIRST), budget_rule=False)       # the first two are approved on their own (at most about 0.5 GPU-h)
    gate = {n: health_of(n) for n, _, _ in FIRST}
    R["gate"] = gate
    R["lanes"] = {"first": first_log}
    if any(v["failed"] for v in gate.values()):
        R["stopped"] = "numerical failure in the first two runs (Amendment 4c): no further run started: " + ", ".join(n for n, v in gate.items() if v["failed"])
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
    json.dump(R, open(os.path.join(WORK, "job_j_results.json"), "w"), indent=1)
    print("TOTAL", R["total_seconds"], "s; GPU seconds", R["gpu_seconds_total"], "; not run:", R["not_run"], flush=True)
