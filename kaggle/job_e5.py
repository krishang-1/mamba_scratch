"""Job E5 (NOT PUSHED, NOT RUN): language-model parity runs of EXPERIMENTS.md E5 on the private dataset krishangraju/tinystories-bpe4096-100m, internet off.

Before this job may be pushed: an amendment must fix the learning rate (and warmup) and approve the cost (estimate 3 seeds x (12 + 9 min) = 1.1 GPU-h from the measured step
times); set LR below. The dataset is attached through kernel-metadata (dataset_sources) and appears under /kaggle/input/.
Dry run on the laptop: set E5_DATA to the local prepared directory and E5_DEVICE=cpu E5_SCAN=fast E5_STEPS=3 (scripts/run_e5.py does the work).
"""
import base64, glob, io, json, os, shutil, subprocess, sys, time, zipfile

LR = None                                   # fixed by a future amendment; the job refuses to start without it
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
DEVICE, SCAN, STEPS = os.environ.get("E5_DEVICE", "cuda:0"), os.environ.get("E5_SCAN", "kernel"), os.environ.get("E5_STEPS")


def find_data():
    """Directory holding train.u16.bin, val.u16.bin, counts.json: E5_DATA, else the attached Kaggle dataset."""
    if os.environ.get("E5_DATA"):
        return os.environ["E5_DATA"]
    hits = glob.glob("/kaggle/input/**/train.u16.bin", recursive=True)
    if len(hits) != 1:
        raise SystemExit(f"expected exactly one attached dataset with train.u16.bin, found {hits}")
    return os.path.dirname(hits[0])


if __name__ == "__main__":
    if LR is None and not os.environ.get("E5_LR"):
        raise SystemExit("E5 learning rate not fixed: needs an amendment to EXPERIMENTS.md first")
    lr = os.environ.get("E5_LR") or LR
    data = find_data()
    if "PAYLOAD" in globals():
        shutil.rmtree(REPO, ignore_errors=True)
        zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
    else:
        REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results = {}
    for seed in (0, 1, 2):
        for model in ("mamba", "transformer"):
            cmd = [sys.executable, "scripts/run_e5.py", "--data", data, "--model", model, "--lr", str(lr), "--seed", str(seed), "--out", os.path.join(WORK, "e5"),
                   "--device", DEVICE, "--scan", SCAN] + (["--steps", STEPS, "--batch", "2", "--warmup", "1", "--eval-batches", "2", "--eval-every", STEPS] if STEPS else [])
            t = time.time()
            r = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": REPO})
            results[f"{model}_s{seed}"] = {"returncode": r.returncode, "seconds": round(time.time() - t, 1), "tail": (r.stdout + r.stderr)[-500:]}
            print(model, seed, results[f"{model}_s{seed}"]["returncode"], flush=True)
    json.dump(results, open(os.path.join(WORK, "job_e5_results.json"), "w"), indent=1)
