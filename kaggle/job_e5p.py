"""Job E5P (NOT PUSHED, NOT RUN): the learning-rate pilot of the draft EXPERIMENTS.md Amendment 5, on the private dataset krishangraju/tinystories-bpe4096-100m, internet off.

Both models, lr in {3e-4, 1e-3, 3e-3}, one seed (0), 610 steps (10% of E5's 6,100) with a 30-step warmup, 100 validation batches at the end: 6 short runs, estimate 0.2 GPU-h
(Amendment 5). The runs go one after the other on GPU 0. Needs the approval of Amendment 5 first; the job does not check that, the person who pushes it does.
Dry run on the laptop: E5_DATA=<prepared directory> E5_DEVICE=cpu E5_SCAN=fast E5_STEPS=3 E5_LRS=1e-3 (scripts/run_e5.py does the work).
"""
import base64, glob, io, json, os, shutil, subprocess, sys, time, zipfile

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
DEVICE, SCAN = os.environ.get("E5_DEVICE", "cuda:0"), os.environ.get("E5_SCAN", "kernel")
STEPS = os.environ.get("E5_STEPS", "610")
LRS = os.environ.get("E5_LRS", "3e-4,1e-3,3e-3").split(",")


def find_data():
    if os.environ.get("E5_DATA"):
        return os.environ["E5_DATA"]
    hits = glob.glob("/kaggle/input/**/train.u16.bin", recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one attached dataset with train.u16.bin, found {hits}")
    return os.path.dirname(hits[0])


if __name__ == "__main__":
    data = find_data()
    if "PAYLOAD" in globals():
        shutil.rmtree(REPO, ignore_errors=True)
        zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
    else:
        REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results, t_all = {}, time.time()
    for lr in LRS:
        for model in ("mamba", "transformer"):
            cmd = [sys.executable, "scripts/run_e5.py", "--data", data, "--model", model, "--lr", lr, "--seed", "0", "--out", os.path.join(WORK, "e5_pilot"),
                   "--device", DEVICE, "--scan", SCAN, "--steps", STEPS, "--warmup", "30", "--eval-batches", "100", "--eval-every", STEPS]
            if os.environ.get("E5_STEPS"):
                cmd += ["--batch", "2"]
            t = time.time()
            r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": REPO})
            results[f"{model}_lr{lr}"] = {"returncode": r.returncode, "seconds": round(time.time() - t, 1), "tail": (r.stdout + r.stderr)[-500:]}
            print(model, lr, results[f"{model}_lr{lr}"]["returncode"], results[f"{model}_lr{lr}"]["seconds"], flush=True)
    results["total_seconds"] = round(time.time() - t_all, 1)
    json.dump(results, open(os.path.join(WORK, "job_e5p_results.json"), "w"), indent=1)
