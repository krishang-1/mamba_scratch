"""Job E5: language-model parity runs (EXPERIMENTS.md E5 row, Amendments 5, 8 and 10) on the private dataset krishangraju/tinystories-bpe4096-100m, internet off.

6 runs: Mamba and the matched transformer x seeds {0, 1, 2}, 6,100 steps, 300-step warmup, batch 32, L=512, fp16 AMP, B14 fix. Each model has its own learning rate, fixed by Amendment 10 from the
pilots (Mamba 1e-2, transformer 3e-3). Two lanes (one per T4), seed by seed. Budget rule (Amendment 9): no run is started if GPU seconds used + remaining time of the runs in progress + its own
estimate, all estimates at 1.1 x the measured time, exceeds BUDGET_S (1.1 x the estimate of the job). A numerical failure of a run (Amendment 4a) does not stop the job: it is reported per run,
not tuned away (Amendment 8c). Results: /kaggle/working/job_e5_results.json and /kaggle/working/e5/<run>/.
Dry runs on the laptop: E5_DRYRUN=fake (no training), or E5_DRYRUN=cpu with E5_DATA=<prepared directory> (3 steps of each run on the CPU).
"""
import base64, glob, io, json, os, shutil, subprocess, sys, threading, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
OUT = os.path.join(WORK, "e5")
E5_APPROVED = True          # set by hand 2026-12-15 after Amendment 10 (learning rates) was committed and pushed; the user approved the full E5 up to 1.5 GPU-h (1.1 x the estimate) overnight
LR = globals().get("LR_OVERRIDE", {"mamba": 1e-2, "transformer": 3e-3})   # Amendment 10 (pilot rule of Amendments 5b and 8b); job e5s (Amendment 12) prepends the refined rate of the model to rerun, and only that model runs
MAMBA_EST, TRANSFORMER_EST, FIRST_RUN_ALLOWANCE = 922, 570, 430     # Amendment 10: measured pilot step times, 7 validations of 300 batches per run; the largest first-run overhead seen (429 s)
MARGIN = 1.1                                                     # Amendment 9: projections use 1.1 x the measured time, the job cap is 1.1 x its estimate
EST = {"mamba": MAMBA_EST, "transformer": TRANSFORMER_EST}
BUDGET_S = float(os.environ.get("E5_BUDGET_S", globals().get("CAP_S", MARGIN * (3 * sum(EST[m] for m in LR) + FIRST_RUN_ALLOWANCE))))   # job e5s: CAP_S from Amendment 12
DRY = os.environ.get("E5_DRYRUN")
FAKE_FAIL = set(filter(None, os.environ.get("E5_FAKE_FAIL", "").split(",")))

if not DRY and not E5_APPROVED:
    raise SystemExit("E5 is not approved: set E5_APPROVED = True only after Amendment 10 is committed and pushed")
if not DRY:
    shutil.rmtree(REPO, ignore_errors=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)       # PAYLOAD is prepended by kaggle/build_job.py
else:
    REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, REPO)
R = {"runs": {}, "lanes": {}, "lr": LR}
try:
    import torch
    R["environment"] = {"python": sys.version.split()[0], "torch": torch.__version__, "gpu_count": torch.cuda.device_count(),
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    import triton
    R["environment"]["triton"] = triton.__version__
except BaseException as e:
    R["environment_error"] = f"{type(e).__name__}: {e}"
print(R, flush=True)


def find_data():
    """Directory holding train.u16.bin, val.u16.bin, counts.json: E5_DATA, else the attached Kaggle dataset."""
    if os.environ.get("E5_DATA"):
        return os.environ["E5_DATA"]
    hits = glob.glob("/kaggle/input/**/train.u16.bin", recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one attached dataset with train.u16.bin, found {hits}")
    return os.path.dirname(hits[0])


def name_of(model, seed):
    return f"e5_{model}_lr{LR[model]:g}_s{seed}"


QUEUE = [(name_of(m, s), m, s, EST[m]) for s in (0, 1, 2) for m in ("mamba", "transformer") if m in LR]
LOCK = threading.Lock()
STATE = {"done_s": 0.0, "running": {}, "finished": {}}


def projected(next_est):
    """GPU seconds used + remaining time of the runs in progress + the estimate of the run about to start, estimates at MARGIN x. Call with LOCK held."""
    now = time.time()
    in_progress = sum(max(0.0, MARGIN * est - (now - t)) for t, est in STATE["running"].values())
    return STATE["done_s"] + in_progress + MARGIN * next_est


def command(name, model, seed, data):
    if DRY == "fake":
        bad = name in FAKE_FAIL
        body = ("import os,json; d=r'%s/%s'; os.makedirs(d, exist_ok=True); "
                "open(d+'/metrics.jsonl','w').write(json.dumps({'step':100,'loss':0.5,'grad_norm':1.0,'loss_scale':%s})+'\\n'); "
                "open(d+'/summary.json','w').write(json.dumps({'loss':2.0,'script_seconds':1.0,'steps':100}))" % (OUT, name, "0.25" if bad else "65536.0"))
        return f'"{sys.executable}" -c "{body}"'
    extra = " --device cpu --scan fast --steps 3 --batch 2 --warmup 1 --eval-batches 2 --eval-every 3" if DRY == "cpu" else " --device cuda:0 --scan kernel --eval-every 1000"
    return f'"{sys.executable}" scripts/run_e5.py --data "{data}" --model {model} --lr {LR[model]} --seed {seed} --out "{OUT}"{extra}'


def run_one(g, name, model, seed, data):
    with LOCK:
        t = STATE["running"][name][0]            # registered by lane() in the same critical section as the budget check
    try:
        r = subprocess.run(command(name, model, seed, data), shell=True, cwd=REPO, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "PYTHONPATH": REPO},
                           capture_output=True, text=True, timeout=60 * 60)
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
    print(name, rc, round(dt, 1), "s", flush=True)
    return {"run": name, "gpu": g, "returncode": rc, "seconds": round(dt, 1), "tail": tail if rc != 0 else ""}


def health_of(name):
    """The rule of Amendment 4a for one run. A run without summary.json (crash, timeout) is failed."""
    import run_health as rh
    d = os.path.join(OUT, name)
    if not os.path.exists(os.path.join(d, "summary.json")) or not os.path.exists(os.path.join(d, "metrics.jsonl")):
        return {"failed": True, "reasons": ["no summary.json: crashed or timed out"]}
    rows = [json.loads(line) for line in open(os.path.join(d, "metrics.jsonl"))]
    h = rh.trace_health(rows)
    finite = None
    if os.path.exists(os.path.join(d, "ckpt.pt")):
        ck = torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu", weights_only=False)
        finite = all(torch.isfinite(v).all().item() for v in ck["model"].values())
    failed = rh.numerically_failed(finite, h["min_loss_scale"])
    return {"failed": failed, "reasons": rh.reasons({**h, "params_all_finite": finite}), "min_loss_scale": h["min_loss_scale"], "params_all_finite": finite, "stopped_at_step": h["stopped_at_step"],
            "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"], "max_fp16_tensor": h["max_fp16_tensor"],
            "val_loss": json.load(open(os.path.join(d, "summary.json"))).get("loss")}


def lanes(gpus, queue, data):
    log = []

    def lane(g):
        while True:
            with LOCK:
                if not queue:
                    return
                name, model, seed, est = queue[0]
                if projected(est) > BUDGET_S:
                    log.append({"run": name, "skipped": "budget rule", "projected_s": round(projected(est))})
                    queue.clear()
                    return
                queue.pop(0)
                STATE["running"][name] = (time.time(), est)       # in progress from the moment it is claimed, so the other lane's budget check counts it
            log.append(run_one(g, name, model, seed, data))
    ths = [threading.Thread(target=lane, args=(g,)) for g in gpus]
    [t.start() for t in ths]
    [t.join() for t in ths]
    return log


if __name__ == "__main__":
    gpus = [0, 1] if R.get("environment", {}).get("gpu_count", 0) >= 2 else [0]
    data = find_data()
    R["lanes"] = lanes(gpus, list(QUEUE), data)
    names = [n for n, _, _, _ in QUEUE]
    R["health"] = {n: health_of(n) for n in names if os.path.exists(os.path.join(OUT, n))}
    R["gpu_seconds_total"] = round(STATE["done_s"], 1)
    R["total_seconds"] = round(time.time() - T0, 1)
    R["finished_runs"] = sorted(n for n in names if os.path.exists(os.path.join(OUT, n, "summary.json")))
    R["not_run"] = [n for n in names if n not in R["finished_runs"]]
    json.dump(R, open(os.path.join(WORK, "job_e5_results.json"), "w"), indent=1)
    print("TOTAL", R["total_seconds"], "s; GPU seconds", R["gpu_seconds_total"], "; not run:", R["not_run"], flush=True)
