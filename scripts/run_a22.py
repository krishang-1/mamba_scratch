"""Amendment 22 driver: C6 in the Zoology format at 16 pairs (primary) and 64 pairs (secondary), Mamba and the transformer, lr 3e-3, 90,000
steps, seeds 1, 2, 3, on Kaggle's two T4s.

    python scripts/run_a22.py OUT_DIR RECORD_JSON --cap-s CAP [--dry fake|cpu]

Pairs of runs, in this fixed order: 16 pairs seeds 1, 2, 3, then (only if all three 16-pair pairs finished) a probe, then 64 pairs seeds 1, 2, 3.
A pair is the Mamba run on GPU 0 and the transformer run on GPU 1, started together, so every finished pair is a paired seed.
Budget (Amendment 18 rule in Amendment 21a's wall-clock form; Kaggle charges session wall-clock): a pair starts only if
    wall-clock used so far + 1.5 x the larger of its two estimates <= cap.
The first pair that fails the check is recorded as "not run (budget rule)", and so is everything after it: no later pair starts in its place.
Estimates at 16 pairs: job a19's measured runs (Mamba 2,194.2 s, transformer 2,022.4 s at 90,000 steps). The probe runs both models for 2,000
steps at 64 pairs (one per GPU, together) and starts only if wall-clock + 1.5 x (probe estimate + the 16-pair pair estimate) <= cap; each 64-pair
estimate is the 16-pair one times the ratio of the probe's wall_s at step 2,000 to a19's at 16 pairs (never below 1).
RECORD_JSON is rewritten after every step and every 60 s while runs are in progress; a restart in the same place continues (finished runs are
not repeated, run_experiment.py resumes from a checkpoint, the cut runs' wall-clock counts as used).
--dry fake writes fake runs (accuracy from the env A22_FAKE_ACC, a JSON {run name: seq_acc}, default 0.95; every run takes A22_FAKE_SECONDS
seconds on a fake clock; the probe's wall_s at step 2,000 is a19's times A22_FAKE_RATIO); --dry cpu runs tiny real runs on the CPU. Both only
test this logic.
"""
import argparse
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import budget_rule
import run_health as rh

LR = 3e-3
SEEDS = (1, 2, 3)
MODELS = ("mamba", "transformer")                       # GPU 0, GPU 1
EST_16 = {"mamba": 2194.2, "transformer": 2022.4}       # job a19, 90,000 steps at 16 pairs (results/e4z_a19_runs/a19_record.json)
WALL_2000_16 = {"mamba": 56.687, "transformer": 46.099}  # a19's wall_s at step 2,000 (the Mamba run and the transformer at 1e-3), metrics.jsonl
PROBE_EST = 60.0                                        # a19's 2,000-step timing run took 54.7 s


def name(model, pairs, seed):
    return f"e4z_{model}_p{pairs}_lr{LR:g}_s{seed}"


def environment():
    import torch
    env = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "gpu_count": torch.cuda.device_count()}
    try:
        import triton
    except ImportError:
        return {**env, "triton": None}
    from mamba.ssm_triton import _launch_params
    return {**env, "triton": triton.__version__, "kernel_launch_n16": _launch_params(16),
            "kernel_env": {k: os.environ.get(k) for k in ("MAMBA_KERNEL_BD", "MAMBA_KERNEL_WARPS16")}}


def health(d):
    """Amendment 4a for one run folder: the metrics trace and, if the checkpoint is there, whether every parameter is finite."""
    d = pathlib.Path(d)
    if not (d / "summary.json").exists() or not (d / "metrics.jsonl").exists():
        return {"failed": True, "reasons": ["no summary.json: crashed or timed out"]}
    h = rh.trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
    finite = None
    if (d / "ckpt.pt").exists():
        import torch
        ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
        finite = all(torch.isfinite(v).all().item() for v in ck["model"].values())
    return {"failed": rh.numerically_failed(finite, h["min_loss_scale"]) or h["stopped_at_step"] is not None, "reasons": rh.reasons(h),
            "min_loss_scale": h["min_loss_scale"], "params_all_finite": finite, "stopped_at_step": h["stopped_at_step"],
            "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"], "max_fp16_tensor": h["max_fp16_tensor"]}


class Job:
    def __init__(self, out, record, cap, dry):
        self.out, self.record_path, self.dry = pathlib.Path(out), pathlib.Path(record), dry
        self.out.mkdir(parents=True, exist_ok=True)
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        self.steps, self.probe_steps = (90_000, 2000) if dry is None else (30, 20)
        self.rec = json.loads(self.record_path.read_text()) if self.record_path.exists() else {"runs": [], "not_run": []}
        self.rec["cap_s"] = cap
        lost = self.rec.pop("in_progress", None) or {}
        for run, secs in lost.items():                  # a cut session: its runs restart (or resume); their time is already in wall_s
            self.rec.setdefault("lost", []).append({"run": run, "elapsed_s": secs})
        self.wall_before = self.rec.get("wall_s", 0.0)
        self.t0 = time.time()
        self.fake = 0.0                                 # fake mode: seconds on the fake clock in this process
        self.lock = threading.RLock()

    def wall_now(self):
        return self.wall_before + (self.fake if self.dry == "fake" else time.time() - self.t0)

    def save(self):
        with self.lock:
            self.rec["wall_s"] = round(self.wall_now(), 1)
            tmp = self.record_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.rec, indent=1))
            tmp.replace(self.record_path)

    def command(self, model, pairs, seed, steps, out):
        if self.dry == "fake":
            n = name(model, pairs, seed)
            acc = json.loads(os.environ.get("A22_FAKE_ACC", "{}")).get(n, 0.95)
            wall = WALL_2000_16[model] * steps / 2000 * float(os.environ.get("A22_FAKE_RATIO", "1"))
            body = ("import os,json,sys; d=sys.argv[1]; os.makedirs(d, exist_ok=True); "
                    "open(d+'/metrics.jsonl','w').write(json.dumps({'step':%d,'wall_s':%r,'loss':0.5,'grad_norm':1.0,'loss_scale':65536.0})+'\\n'); "
                    "open(d+'/summary.json','w').write(json.dumps({'token_acc':%r,'seq_acc':%r,'steps':%d,'cuda_visible':os.environ.get('CUDA_VISIBLE_DEVICES')}))"
                    % (steps, wall, acc, acc, steps))
            return [sys.executable, "-c", body, str(pathlib.Path(out) / n)]
        dev = ["--device", "cpu", "--scan", "fast"] if self.dry == "cpu" else ["--device", "cuda"]
        return [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "e4z", "--model", model, "--pairs", str(pairs), "--seed", str(seed),
                "--lr", str(LR), "--steps", str(steps), "--out", str(out), *dev]

    def execute(self, label, model, pairs, seed, steps, out, lane):
        t0 = time.time()
        with self.lock:
            self.rec.setdefault("in_progress", {})[label] = 0.0
            self.save()
        p = subprocess.Popen(self.command(model, pairs, seed, steps, out), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": str(lane)})
        done = threading.Event()

        def beat():
            while not done.wait(60):
                with self.lock:
                    self.rec["in_progress"][label] = round(time.time() - t0, 1)
                    self.save()
        threading.Thread(target=beat, daemon=True).start()
        tail = p.communicate()[0][-1500:]
        done.set()
        dt = float(os.environ.get("A22_FAKE_SECONDS", "1")) if self.dry == "fake" else time.time() - t0
        with self.lock:
            self.rec["in_progress"].pop(label, None)
            if not self.rec["in_progress"]:
                self.rec.pop("in_progress")
        return p.returncode, round(dt, 1), tail

    def together(self, jobs):
        """Run (label, model, pairs, seed, steps, out) jobs at once, each on its model's GPU (Mamba 0, transformer 1); returns [(rc, seconds, tail)].
        The fake clock advances by the longest."""
        res = [None] * len(jobs)

        def go(i):
            res[i] = self.execute(*jobs[i], lane=MODELS.index(jobs[i][1]))
        ths = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
        [t.start() for t in ths]
        [t.join() for t in ths]
        if self.dry == "fake":
            self.fake += max(r[1] for r in res)
        return res

    def health(self, run):
        return health(self.out / run)

    def fits(self, est):
        """The budget check; returns (ok, projected wall-clock)."""
        proj = self.wall_now() + budget_rule.WORST * est
        return proj <= self.rec["cap_s"], round(proj, 1)

    def pair(self, pairs, seed, est):
        """One Mamba run (GPU 0) and one transformer run (GPU 1) at this pair count and seed; False if the budget rule stopped it."""
        done = {r["run"] for r in self.rec["runs"]}
        todo = [m for m in MODELS if name(m, pairs, seed) not in done]          # after a restart, only the half that did not finish
        if not todo:
            return True
        ok, proj = self.fits(max(est[m] for m in todo))
        if not ok:
            self.rec["not_run"].append({"pairs": pairs, "seed": seed, "reason": "budget rule", "projected_s": proj})
            self.save()
            return False
        res = self.together([(name(m, pairs, seed), m, pairs, seed, self.steps, self.out) for m in todo])
        with self.lock:
            for m, (rc, dt, tail) in zip(todo, res):
                n = name(m, pairs, seed)
                self.rec["runs"].append({"run": n, "model": m, "pairs": pairs, "seed": seed, "lane": MODELS.index(m), "returncode": rc, "seconds": dt,
                                         "estimate_s": est[m], "health": self.health(n), "tail": tail if rc else ""})
                print(n, rc, dt, "s", flush=True)
            self.save()
        return True

    def probe(self):
        """2,000 steps of each model at 64 pairs, together; returns the 64-pair estimates, or None if the budget rule stopped it."""
        if "probe" in self.rec:
            return self.rec["estimates_s"]["64"]
        ok, proj = self.fits(PROBE_EST + max(EST_16.values()))
        if not ok:
            self.rec["not_run"].append({"pairs": 64, "seed": None, "reason": "budget rule (probe)", "projected_s": proj})
            self.save()
            return None
        out = self.out / "probe"
        res = self.together([(f"probe_{m}", m, 64, SEEDS[0], self.probe_steps, out) for m in MODELS])
        probe, est = {}, {}
        for m, (rc, dt, tail) in zip(MODELS, res):
            rows = [json.loads(line) for line in (out / name(m, 64, SEEDS[0]) / "metrics.jsonl").open()]
            wall = next(r["wall_s"] for r in rows if r.get("step") == self.probe_steps and "loss" in r)
            ratio = max(1.0, wall / (WALL_2000_16[m] * self.probe_steps / 2000))
            probe[m] = {"returncode": rc, "seconds": dt, "wall_s_at_step": wall, "step": self.probe_steps, "ratio": round(ratio, 4)}
            est[m] = round(EST_16[m] * ratio, 1)
        self.rec["probe"] = probe
        self.rec["estimates_s"]["64"] = est
        self.save()
        return est

    def main(self):
        self.rec.setdefault("environment", environment())
        self.rec.setdefault("estimates_s", {"16": dict(EST_16)})
        self.save()
        stopped = False
        for s in SEEDS:
            if stopped or not self.pair(16, s, EST_16):
                stopped = True
                if not any(x["pairs"] == 16 and x["seed"] == s for x in self.rec["not_run"]):
                    self.rec["not_run"].append({"pairs": 16, "seed": s, "reason": "budget rule (an earlier pair was not run)"})
        arm16 = all(any(r["run"] == name(m, 16, s) for r in self.rec["runs"]) for m in MODELS for s in SEEDS)
        est = self.probe() if arm16 else None
        if not arm16:
            self.rec["not_run"].append({"pairs": 64, "seed": None, "reason": "the 16-pair arm did not finish"})
        stopped = est is None
        for s in SEEDS:
            if stopped or not self.pair(64, s, est):
                stopped = True
                if not any(x["pairs"] == 64 and x["seed"] == s for x in self.rec["not_run"]):
                    self.rec["not_run"].append({"pairs": 64, "seed": s, "reason": "budget rule (an earlier step was not run)"})
        self.save()
        print("DONE wall_s", self.rec["wall_s"], "runs", len(self.rec["runs"]), "not run", self.rec["not_run"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("record")
    ap.add_argument("--cap-s", type=float, required=True)
    ap.add_argument("--dry", choices=["fake", "cpu"])
    a = ap.parse_args()
    Job(a.out, a.record, a.cap_s, a.dry).main()
