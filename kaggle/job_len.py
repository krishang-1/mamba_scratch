"""Job LEN: exploratory length evaluation of the 30 induction-heads checkpoints of Job M at L = 1024, 4096 and 16384 (EXPERIMENTS.md Amendment 11).

Decided after the ceiling was seen (Amendment 11 says so): this CANNOT settle C3, C4 or C5, which were read from the L=256 results of Job M. Eval only, one GPU, no training. The checkpoints and
config.json files are the output of the Kaggle kernel krishangraju/mamba-scratch-job-m, attached as a kernel source (/kaggle/input/mamba-scratch-job-m/...). Each model is also evaluated at
L=256 (the training length) as a check that the checkpoint loaded: that number is on newly generated sequences, so it equals Job M's only up to sampling error.
Budget (Amendments 9, 11): a model is not evaluated if GPU seconds used + 1.1 x its estimate exceeds BUDGET_S. If no checkpoint is found nothing runs and the result says so.
Dry run on the laptop: LEN_INPUT=<folder of run folders> LEN_DEVICE=cpu LEN_SCAN=fast LEN_LENGTHS=256,512 LEN_NMIN=8 LEN_LIMIT=2.
Results: /kaggle/working/job_len_results.json
"""
import base64, glob, io, json, math, os, re, shutil, sys, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
LEN_APPROVED = True          # set by hand 2026-12-15 after Amendment 11 was committed and pushed; approved overnight within 2.0 GPU-h in total, this job under 0.3 GPU-h
PER_MODEL_EST, ALLOWANCE, MARGIN = 7.0, 430.0, 1.1       # Amendment 11: E1 evaluated 7 lengths (256 to 16384) in 9.3 s (Job J); these 4 lengths are about 70% of its tokens; allowance = first-run Triton compile
BUDGET_S = float(os.environ.get("LEN_BUDGET_S", MARGIN * (30 * PER_MODEL_EST + ALLOWANCE)))
DEVICE = os.environ.get("LEN_DEVICE", "cuda:0")
LENGTHS = [int(x) for x in os.environ.get("LEN_LENGTHS", "256,1024,4096,16384").split(",")]
NAME = re.compile(r"^e3ih_mamba_([A-Za-z0-9]+)_lr([0-9.e+-]+)_s(\d+)$")

if "PAYLOAD" in globals():
    if not LEN_APPROVED:
        raise SystemExit("Amendment 11 not approved")
    shutil.rmtree(REPO, ignore_errors=True)
    zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
else:
    REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
import torch
from mamba.config import MambaConfig
from mamba.data import InductionTask, induction_batch
from mamba.eval import eval_lengths
from mamba.model import MambaLM

R = {"models": {}, "lengths": LENGTHS, "budget_s": BUDGET_S, "environment": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
root = os.environ.get("LEN_INPUT")
pattern = os.path.join(root, "*", "ckpt.pt") if root else "/kaggle/input/**/ckpt.pt"
ckpts = sorted(p for p in glob.glob(pattern, recursive=True) if NAME.match(os.path.basename(os.path.dirname(p))))
if os.environ.get("LEN_LIMIT"):
    ckpts = ckpts[:int(os.environ["LEN_LIMIT"])]
R["checkpoints_found"] = len(ckpts)
print("checkpoints found:", len(ckpts), flush=True)
done_s, t_first = 0.0, None
if not ckpts:
    R["blocked"] = "no ckpt.pt of Job M found under /kaggle/input: the kernel output was not attached or does not hold the checkpoints"
for p in ckpts:
    d = os.path.dirname(p)
    name = os.path.basename(d)
    est = PER_MODEL_EST
    if done_s + MARGIN * est > BUDGET_S:
        R["models"][name] = {"skipped": "budget rule", "used_s": round(done_s, 1)}
        continue
    t = time.time()
    seed = int(NAME.match(name).group(3))
    cfg = json.load(open(os.path.join(d, "config.json")))["model"]
    cfg["scan"] = os.environ.get("LEN_SCAN", cfg["scan"])          # LEN_SCAN=fast only for the dry run on the laptop
    model = MambaLM(MambaConfig(**cfg)).to(DEVICE)
    ck = torch.load(p, map_location="cpu", weights_only=False)
    model.load_state_dict(ck["model"])
    params_finite = all(torch.isfinite(v).all().item() for v in model.state_dict().values())
    res = eval_lengths(model, lambda L: (lambda bs, i, T=InductionTask(seq_len=L, vocab=16): induction_batch(T, bs, seed, "eval", i)),
                       LENGTHS, n_min=int(os.environ.get("LEN_NMIN", 1000)), device=DEVICE, amp=DEVICE.startswith("cuda"))
    R["models"][name] = {"step": ck.get("step"), "params_finite": params_finite,
                         "seq_acc": {str(L): v["seq_acc"] for L, v in res.items()}, "seq_acc_interval": {str(L): v["seq_acc_interval"] for L, v in res.items()},
                         "loss": {str(L): v["loss"] for L, v in res.items()}, "n_seq": {str(L): v["n_seq"] for L, v in res.items()},
                         "batch": {str(L): v["batch"] for L, v in res.items()}, "nonfinite_loss": any(not math.isfinite(v["loss"]) for v in res.values())}
    dt = time.time() - t
    done_s += dt
    t_first = t_first or dt
    R["models"][name]["seconds"] = round(dt, 1)
    print(name, {L: round(v["seq_acc"], 3) for L, v in res.items()}, round(dt, 1), "s", flush=True)
R["gpu_seconds_total"] = round(done_s, 1)
R["total_seconds"] = round(time.time() - T0, 1)
R["not_evaluated"] = [n for n, v in R["models"].items() if "skipped" in v]
json.dump(R, open(os.path.join(WORK, "job_len_results.json"), "w"), indent=1)
print("TOTAL", R["total_seconds"], "s; GPU seconds", R["gpu_seconds_total"], "; not evaluated:", R["not_evaluated"], flush=True)
