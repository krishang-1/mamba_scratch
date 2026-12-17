"""Job E5P: the learning-rate pilot of EXPERIMENTS.md Amendment 5 (jobs e5p, e5q, e5r; Amendments 8 and 12), on the private dataset krishangraju/tinystories-bpe4096-100m, internet off.

Both models, lr in {3e-4, 1e-3, 3e-3}, one seed (0), 610 steps (10% of E5's 6,100) with a 30-step warmup, 100 validation batches at the end: 6 short runs, estimate 0.2 GPU-h
(Amendment 5). The runs go one after the other on GPU 0. Logs the fp16 headroom every 100 steps and applies the health rule of Amendment 4a to every run (in the results json). Needs the approval of Amendment 5 first; the job does not check that, the person who pushes it does.
Dry run on the laptop: E5_DATA=<prepared directory> E5_DEVICE=cpu E5_SCAN=fast E5_STEPS=3 E5_LRS=1e-3 (scripts/run_e5.py does the work).
"""
import base64, glob, io, json, os, shutil, subprocess, sys, time, zipfile

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
DEVICE, SCAN = os.environ.get("E5_DEVICE", "cuda:0"), os.environ.get("E5_SCAN", "kernel")
STEPS = os.environ.get("E5_STEPS", "610")
LRS = os.environ.get("E5_LRS", globals().get("LRS_DEFAULT", "3e-4,1e-3,3e-3")).split(",")      # job e5q: build_job.py prepends LRS_DEFAULT = "1e-2,3e-2" (Amendment 8)
# job e5r (Amendment 12): build_job.py prepends RUNS_DEFAULT, a list of model:lr pairs (each model its own points), and CAP_S. Otherwise every lr runs for both models.
RUNS = [tuple(x.split(":")) for x in globals()["RUNS_DEFAULT"].split(",")] if "RUNS_DEFAULT" in globals() else [(m, lr) for lr in LRS for m in ("mamba", "transformer")]
CAP_S = globals().get("CAP_S")                        # budget rule (Amendment 12): no run starts if the seconds used + 1.1 x its estimate exceed CAP_S
EST_S = {"mamba": 91, "transformer": 58}              # measured steady run times in job e5q (91.2 s, 57.0 s)


def find_data():
    if os.environ.get("E5_DATA"):
        return os.environ["E5_DATA"]
    hits = glob.glob("/kaggle/input/**/train.u16.bin", recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one attached dataset with train.u16.bin, found {hits}")
    return os.path.dirname(hits[0])


def health_of(d):
    """Amendment 4a rule and the fp16 headroom of one run (scripts/run_health.py); a run without a summary counts as failed."""
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import run_health as rh
    import torch
    if not os.path.exists(os.path.join(d, "summary.json")):
        return {"failed": True, "reasons": ["no summary.json: crashed or timed out"]}
    h = rh.trace_health([json.loads(line) for line in open(os.path.join(d, "metrics.jsonl"))])
    ck = torch.load(os.path.join(d, "ckpt.pt"), map_location="cpu", weights_only=False)
    finite = all(torch.isfinite(v).all().item() for v in ck["model"].values())
    h["params_all_finite"] = finite
    return {"failed": rh.numerically_failed(finite, h["min_loss_scale"]), "reasons": rh.reasons(h), "min_loss_scale": h["min_loss_scale"], "params_all_finite": finite,
            "stopped_at_step": h["stopped_at_step"], "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"], "max_fp16_tensor": h["max_fp16_tensor"],
            "max_fp32_fraction_of_fp16_limit": h["max_fp32_fraction_of_fp16_limit"], "val_loss": json.load(open(os.path.join(d, "summary.json")))["loss"]}


if __name__ == "__main__":
    data = find_data()
    if "PAYLOAD" in globals():
        shutil.rmtree(REPO, ignore_errors=True)
        zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
    else:
        REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results, t_all = {}, time.time()
    if "RUNS_DEFAULT" not in globals():
        r = subprocess.run([sys.executable, "scripts/gradscaler_nan_repro.py", "cuda" if DEVICE.startswith("cuda") else "cpu"], cwd=REPO, capture_output=True, text=True)
        results["gradscaler_nan_repro"] = (r.stdout + r.stderr)[-1500:]          # evidence for REPORT 8.6 (standalone, plain PyTorch), a few seconds
        print(results["gradscaler_nan_repro"], flush=True)
    used, results["not_run"] = 0.0, []
    for model, lr in RUNS:
        if CAP_S is not None and used + 1.1 * EST_S[model] > CAP_S:
            results["not_run"].append(f"{model}_lr{lr}")
            print("budget rule: not run", model, lr, round(used, 1), flush=True)
            continue
        cmd = [sys.executable, "scripts/run_e5.py", "--data", data, "--model", model, "--lr", lr, "--seed", "0", "--out", os.path.join(WORK, "e5_pilot"),
               "--device", DEVICE, "--scan", SCAN, "--steps", STEPS, "--warmup", "30", "--eval-batches", "100", "--eval-every", STEPS, "--headroom-every", "100"]
        if os.environ.get("E5_STEPS"):
            cmd += ["--batch", "2"]
        t = time.time()
        r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": REPO})
        used += time.time() - t
        results[f"{model}_lr{lr}"] = {"returncode": r.returncode, "seconds": round(time.time() - t, 1), "tail": (r.stdout + r.stderr)[-500:]}
        results[f"{model}_lr{lr}"]["health"] = health_of(os.path.join(WORK, "e5_pilot", f"e5_{model}_lr{float(lr):g}_s0"))
        print(model, lr, results[f"{model}_lr{lr}"]["returncode"], results[f"{model}_lr{lr}"]["seconds"], results[f"{model}_lr{lr}"]["health"], flush=True)
    results["run_seconds_total"] = round(used, 1)
    results["total_seconds"] = round(time.time() - t_all, 1)
    json.dump(results, open(os.path.join(WORK, "job_e5p_results.json"), "w"), indent=1)
