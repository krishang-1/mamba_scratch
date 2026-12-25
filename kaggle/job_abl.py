"""Jobs abl0, abl1: Amendment 20 (MQAR format ablation, transformer, CPU fp32) on a CPU-only Kaggle session, as Amendment 21b sets it.
build_job.py prepends SEEDS = [0] (abl0) or [1] (abl1). The 8 cells of the seed run one at a time, 4 torch threads each, with the code and settings of
scripts/mqar_ablation.py; no new run starts after 10.5 h of session time. A run that raises is recorded and the next one starts.

Results: /kaggle/working/cpu_mqar_ablation_runs/<cell>_s<seed>.json and runs/<cell>_s<seed>/ (metrics.jsonl, config.json), /kaggle/working/job_abl.json.
"""
import base64, io, json, os, platform, sys, time, traceback, zipfile

T0 = time.time()
LIMIT_S = 10.5 * 3600
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]
import pathlib  # noqa: E402

import torch  # noqa: E402
from mqar_ablation import CELLS, cell_name, one  # noqa: E402

out = pathlib.Path(WORK) / "cpu_mqar_ablation_runs"
out.mkdir(parents=True, exist_ok=True)
R = {"commit": globals().get("COMMIT"), "dirty": globals().get("DIRTY"), "seeds": SEEDS, "runs": [],
     "environment": {"torch": torch.__version__, "python": platform.python_version(), "cpu_count": os.cpu_count(), "processor": platform.processor(),
                     "cuda_available": torch.cuda.is_available(), "torch_config": torch.__config__.parallel_info()}}


def save():
    R["session_seconds"] = round(time.time() - T0, 1)
    (pathlib.Path(WORK) / "job_abl.json").write_text(json.dumps(R, indent=1))


for s in SEEDS:
    for c in CELLS:
        n = f"{cell_name(c)}_s{s}"
        if time.time() - T0 > LIMIT_S:
            R["runs"].append({"run": n, "result": "not run (time limit)"})
            continue
        t = time.time()
        try:
            rec = one(c, s, 3000, out, 4)
            R["runs"].append({"run": n, "result": "done", "token_acc": rec["token_acc"], "seq_acc": rec["seq_acc"], "seconds": rec["seconds"]})
        except Exception:
            R["runs"].append({"run": n, "result": "error", "seconds": round(time.time() - t, 1), "traceback": traceback.format_exc()[-2000:]})
        print(R["runs"][-1], flush=True)
        save()
save()
print("done", R["session_seconds"])
