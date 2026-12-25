"""Amendment 19 driver: timing run, 3 transformer runs at 16 pairs, then one Mamba run only if the transformer learns.

    python scripts/run_a19.py OUT_DIR RECORD_JSON --cap-s CAP [--lanes 1|2] [--cap-kind gpu|wall] [--dry fake|cpu]

OUT_DIR gets the run folders; RECORD_JSON is the job's own record, rewritten after every step and every 60 s while runs are in progress, so a
restart after a cut session continues: finished runs are not repeated, run_experiment.py resumes a run from its checkpoint, and the time the cut
runs had spent counts as used (Amendment 19d).
Budget (Amendment 18 rule, worst case 1.5 x estimate):
  --cap-kind gpu (19d, Colab, one lane): a run starts only if GPU seconds used + 1.5 x its estimate <= cap.
  --cap-kind wall (19f, Kaggle, two lanes): the cap is the session's wall-clock, which is what Kaggle charges; a run starts only if the wall-clock
     used so far + 1.5 x its estimate <= cap. A run that starts this way ends by the cap unless it takes more than 1.5 x its estimate.
--lanes 2: the transformer runs share two GPUs (CUDA_VISIBLE_DEVICES 0 and 1, rates in order); the timing run and the Mamba run use GPU 0.
--dry fake writes fake runs (accuracies from the env A19_FAKE_ACC, a JSON {run name: seq_acc}; each counts A19_FAKE_SECONDS seconds, also on a fake
wall clock per lane; the timing run's wall_s is job r's times A19_FAKE_SPEED); --dry cpu runs tiny real runs on the CPU. Both only test this logic.
"""
import argparse
import json
import os
import pathlib
import queue
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))   # the job starts this file as a script: without the root, `mamba` is not importable here (B21)
import analyze_a19
import budget_rule
import run_health as rh

JOB_R_WALL_AT_2000 = 48.743                                   # job r, e4z_transformer_p16_lr0.001_s0, training row at step 2,000
JOB_R_30K_S = {"transformer": 715.4, "mamba": 792.7}         # job r's slowest run at 16 pairs per model, 30,000 steps
LRS = (3e-4, 1e-3, 3e-3)


def name(model, lr):
    return f"e4z_{model}_p16_lr{lr:g}_s0"


def environment():
    """Versions for the run record. Triton missing gives triton None; Triton present but the kernel module unimportable raises (B21 recorded None)."""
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


class Job:
    def __init__(self, out, record, cap, dry, lanes=1, cap_kind="gpu"):
        self.out, self.record_path, self.dry, self.lanes, self.cap_kind = pathlib.Path(out), pathlib.Path(record), dry, lanes, cap_kind
        self.out.mkdir(parents=True, exist_ok=True)
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        self.steps, self.timing_steps = (90_000, 2000) if dry is None else (30, 20)
        self.rec = json.loads(self.record_path.read_text()) if self.record_path.exists() else {"runs": [], "used_s": 0.0, "skipped": []}
        self.rec.update(cap_s=cap, cap_kind=cap_kind, lanes=lanes)
        lost = self.rec.pop("in_progress", None) or {}
        if "run" in lost:                                      # the one-lane form of an older record
            lost = {lost["run"]: lost["elapsed_s"]}
        for run, secs in lost.items():                         # a cut session: the time of its runs counts as used (19d)
            self.rec["used_s"] = round(self.rec["used_s"] + secs, 1)
            self.rec.setdefault("lost", []).append({"run": run, "elapsed_s": secs})
        self.wall_before = self.rec.get("wall_s", 0.0)        # saved every 60 s, the cut runs' time included
        self.t0 = time.time()
        self.fake_timing = 0.0                                 # fake mode only: the timing run's seconds, if it ran in this process
        self.clock = {g: 0.0 for g in range(lanes)}            # fake mode only: seconds each lane has run in this process
        self.lock = threading.RLock()

    def save(self):
        with self.lock:
            self.rec["wall_s"] = round(self.wall_now(), 1)
            tmp = self.record_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.rec, indent=1))
            tmp.replace(self.record_path)

    def wall_now(self, lane=None):
        """Wall-clock seconds used by the job, earlier sessions included; in fake mode the fake clock of the lane (or the latest lane)."""
        if self.dry == "fake":
            return self.wall_before + self.fake_timing + (max(self.clock.values()) if lane is None else self.clock[lane])
        return self.wall_before + time.time() - self.t0

    def command(self, model, lr, steps, out):
        if self.dry == "fake":
            n = name(model, lr)
            acc = json.loads(os.environ.get("A19_FAKE_ACC", "{}")).get(n, 0.0)
            body = ("import os,json,sys; d=sys.argv[1]; os.makedirs(d, exist_ok=True); "
                    "open(d+'/metrics.jsonl','w').write(json.dumps({'step':%d,'wall_s':48.743*%d/2000*%s,'loss':0.5,'grad_norm':1.0,'loss_scale':65536.0})+'\\n'); "
                    "open(d+'/summary.json','w').write(json.dumps({'token_acc':%r,'seq_acc':%r,'steps':%d,'script_seconds':1.0,'cuda_visible':os.environ.get('CUDA_VISIBLE_DEVICES')}))" % (steps, steps, os.environ.get('A19_FAKE_SPEED', '1'), acc, acc, steps))
            return [sys.executable, "-c", body, str(pathlib.Path(out) / n)]
        dev = ["--device", "cpu", "--scan", "fast"] if self.dry == "cpu" else ["--device", "cuda"]
        return [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "e4z", "--model", model, "--pairs", "16", "--seed", "0", "--lr", str(lr),
                "--steps", str(steps), "--out", str(out), *dev]

    def execute(self, label, model, lr, steps, out, lane=0):
        """Run one subprocess on GPU `lane`; while it runs, keep its elapsed time in the record (in_progress) so a cut session's time is not lost."""
        t0 = time.time()
        with self.lock:
            self.rec.setdefault("in_progress", {})[label] = 0.0
            self.save()
        p = subprocess.Popen(self.command(model, lr, steps, out), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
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
        dt = float(os.environ.get("A19_FAKE_SECONDS", time.time() - t0)) if self.dry == "fake" else time.time() - t0
        with self.lock:
            self.rec["in_progress"].pop(label, None)
            if not self.rec["in_progress"]:
                self.rec.pop("in_progress")
            self.rec["used_s"] = round(self.rec["used_s"] + dt, 1)
            if label != "timing":
                self.clock[lane] += dt
        return p.returncode, round(dt, 1), tail

    def timing(self):
        if "timing" in self.rec:
            return self.rec["timing"]["r"]
        rc, dt, tail = self.execute("timing", "transformer", 1e-3, self.timing_steps, self.out / "timing")
        self.fake_timing = dt if self.dry == "fake" else 0.0
        rows = [json.loads(line) for line in (self.out / "timing" / name("transformer", 1e-3) / "metrics.jsonl").open()]
        wall = next(r["wall_s"] for r in rows if r.get("step") == self.timing_steps and "loss" in r)
        ref = JOB_R_WALL_AT_2000 * self.timing_steps / 2000
        r = max(1.0, wall / ref)
        self.rec["timing"] = {"returncode": rc, "seconds": dt, "wall_s_at_step": wall, "step": self.timing_steps, "job_r_wall_s": ref, "r": r}
        self.rec["estimates_s"] = {m: round(3 * s * r, 1) for m, s in JOB_R_30K_S.items()}
        self.save()
        return r

    def health(self, run):
        d = self.out / run
        if not (d / "summary.json").exists() or not (d / "metrics.jsonl").exists():
            return {"failed": True, "reasons": ["no summary.json: crashed or timed out"]}
        h = rh.trace_health([json.loads(line) for line in (d / "metrics.jsonl").open()])
        finite = None
        if (d / "ckpt.pt").exists():
            import torch
            ck = torch.load(d / "ckpt.pt", map_location="cpu", weights_only=False)
            finite = all(torch.isfinite(v).all().item() for v in ck["model"].values())
        h["params_all_finite"] = finite
        return {"failed": rh.numerically_failed(finite, h["min_loss_scale"]) or h["stopped_at_step"] is not None, "reasons": rh.reasons(h),
                "min_loss_scale": h["min_loss_scale"], "params_all_finite": finite, "stopped_at_step": h["stopped_at_step"],
                "headroom_flag": h["headroom_flag"], "max_fp16_fraction": h["max_fp16_fraction"], "max_fp16_tensor": h["max_fp16_tensor"]}

    def projected(self, est, lane):
        if self.cap_kind == "wall":
            return self.wall_now(lane) + budget_rule.WORST * est
        return budget_rule.projected(self.rec["used_s"], [], est, time.time())

    def run(self, model, lr, lane=0):
        n = name(model, lr)
        with self.lock:
            if any(r["run"] == n for r in self.rec["runs"]) or any(s["run"] == n for s in self.rec["skipped"]):
                return
            est = self.rec["estimates_s"][model]
            proj = self.projected(est, lane)
            if proj > self.rec["cap_s"]:
                self.rec["skipped"].append({"run": n, "skipped": "budget rule", "projected_s": round(proj, 1)})
                self.save()
                return
        rc, dt, tail = self.execute(n, model, lr, self.steps, self.out, lane)
        with self.lock:
            self.rec["runs"].append({"run": n, "model": model, "lr": lr, "lane": lane, "returncode": rc, "seconds": dt, "estimate_s": est,
                                     "health": self.health(n), "tail": tail if rc else ""})
            self.save()
        print(n, rc, dt, "s", flush=True)

    def transformer_runs(self):
        """One lane: the rates in order. Two lanes (21a): 3e-4 on GPU 0 and 1e-3 on GPU 1 at once, then 3e-3 on the first GPU to come free
        (in fake mode the lane whose fake clock is lower, GPU 0 on a tie)."""
        if self.lanes == 1:
            for lr in LRS:
                self.run("transformer", lr)
            return
        free = queue.Queue()

        def lane(g):
            self.run("transformer", LRS[g], g)
            free.put(g)
        ths = [threading.Thread(target=lane, args=(g,)) for g in (0, 1)]
        [t.start() for t in ths]
        if self.dry == "fake":
            [t.join() for t in ths]
            g = min((0, 1), key=lambda k: (self.clock[k], k))
        else:
            g = free.get()
        self.run("transformer", LRS[2], g)
        [t.join() for t in ths]

    def main(self):
        self.rec.setdefault("environment", environment())
        self.timing()
        self.transformer_runs()
        runs = analyze_a19.load(self.out, {r["run"]: r["health"] for r in self.rec["runs"]})
        lr = analyze_a19.best_lr(runs)
        self.rec["transformer_learnable_lr"] = lr
        if lr is not None:
            if self.dry == "fake":                                 # the Mamba run starts when both lanes are free
                self.clock[0] = max(self.clock.values())
            self.run("mamba", lr)
        runs = analyze_a19.load(self.out, {r["run"]: r["health"] for r in self.rec["runs"]})
        self.rec["decision"] = analyze_a19.decide(runs)
        self.rec["finished"] = True
        self.save()
        print("DONE used_s", self.rec["used_s"], "wall_s", self.rec["wall_s"], self.rec["decision"]["decision"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("record")
    ap.add_argument("--cap-s", type=float, required=True)
    ap.add_argument("--lanes", type=int, choices=[1, 2], default=1)
    ap.add_argument("--cap-kind", choices=["gpu", "wall"], default="gpu")
    ap.add_argument("--dry", choices=["fake", "cpu"], default=None)
    a = ap.parse_args()
    Job(a.out, a.record, a.cap_s, a.dry, a.lanes, a.cap_kind).main()
