"""Amendment 19 driver (Colab, one T4, in series): timing run, 3 transformer runs at 16 pairs, then one Mamba run only if the transformer learns.

    python scripts/run_a19.py OUT_DIR RECORD_JSON --cap-s CAP [--dry fake|cpu]

OUT_DIR gets the run folders (on Drive if mounted); RECORD_JSON is the job's own record, rewritten after every step and every 60 s while a run is
in progress, so a restart after a cut session continues: finished runs are not repeated, run_experiment.py resumes a run from its checkpoint,
and the time the cut run had spent counts as used (Amendment 19d). Budget rule of Amendment 18 (scripts/budget_rule.py), in series.
--dry fake writes fake runs (accuracies from the env A19_FAKE_ACC, a JSON {run name: seq_acc}; each counts A19_FAKE_SECONDS seconds; the timing
run's wall_s is job r's times A19_FAKE_SPEED);
--dry cpu runs tiny real runs on the CPU. Both are only for testing this logic.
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
import analyze_a19
import budget_rule
import run_health as rh

JOB_R_WALL_AT_2000 = 48.743                                   # job r, e4z_transformer_p16_lr0.001_s0, training row at step 2,000
JOB_R_30K_S = {"transformer": 715.4, "mamba": 792.7}         # job r's slowest run at 16 pairs per model, 30,000 steps
LRS = (3e-4, 1e-3, 3e-3)


def name(model, lr):
    return f"e4z_{model}_p16_lr{lr:g}_s0"


class Job:
    def __init__(self, out, record, cap, dry):
        self.out, self.record_path, self.dry = pathlib.Path(out), pathlib.Path(record), dry
        self.out.mkdir(parents=True, exist_ok=True)
        self.record_path.parent.mkdir(parents=True, exist_ok=True)
        self.steps, self.timing_steps = (90_000, 2000) if dry is None else (30, 20)
        self.rec = json.loads(self.record_path.read_text()) if self.record_path.exists() else {"runs": [], "used_s": 0.0, "skipped": []}
        self.rec["cap_s"] = cap
        lost = self.rec.pop("in_progress", None)
        if lost:                                               # a cut session: its time counts as used (19d)
            self.rec["used_s"] += lost["elapsed_s"]
            self.rec.setdefault("lost", []).append(lost)
        self.lock = threading.Lock()

    def save(self):
        with self.lock:
            tmp = self.record_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.rec, indent=1))
            tmp.replace(self.record_path)

    def command(self, model, lr, steps, out):
        if self.dry == "fake":
            n = name(model, lr)
            acc = json.loads(os.environ.get("A19_FAKE_ACC", "{}")).get(n, 0.0)
            body = ("import os,json,sys; d=sys.argv[1]; os.makedirs(d, exist_ok=True); "
                    "open(d+'/metrics.jsonl','w').write(json.dumps({'step':%d,'wall_s':48.743*%d/2000*%s,'loss':0.5,'grad_norm':1.0,'loss_scale':65536.0})+'\\n'); "
                    "open(d+'/summary.json','w').write(json.dumps({'token_acc':%r,'seq_acc':%r,'steps':%d,'script_seconds':1.0}))" % (steps, steps, os.environ.get('A19_FAKE_SPEED', '1'), acc, acc, steps))
            return [sys.executable, "-c", body, str(pathlib.Path(out) / n)]
        dev = ["--device", "cpu", "--scan", "fast"] if self.dry == "cpu" else ["--device", "cuda"]
        return [sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "e4z", "--model", model, "--pairs", "16", "--seed", "0", "--lr", str(lr),
                "--steps", str(steps), "--out", str(out), *dev]

    def execute(self, label, model, lr, steps, out):
        """Run one subprocess; while it runs, keep its elapsed time in the record (in_progress) so a cut session's time is not lost."""
        t0 = time.time()
        self.rec["in_progress"] = {"run": label, "elapsed_s": 0.0}
        self.save()
        p = subprocess.Popen(self.command(model, lr, steps, out), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "PYTHONPATH": str(ROOT)})
        done = threading.Event()

        def beat():
            while not done.wait(60):
                self.rec["in_progress"]["elapsed_s"] = round(time.time() - t0, 1)
                self.save()
        threading.Thread(target=beat, daemon=True).start()
        tail = p.communicate()[0][-1500:]
        done.set()
        dt = float(os.environ.get("A19_FAKE_SECONDS", time.time() - t0)) if self.dry == "fake" else time.time() - t0
        self.rec.pop("in_progress", None)
        self.rec["used_s"] = round(self.rec["used_s"] + dt, 1)
        return p.returncode, round(dt, 1), tail

    def timing(self):
        if "timing" in self.rec:
            return self.rec["timing"]["r"]
        rc, dt, tail = self.execute("timing", "transformer", 1e-3, self.timing_steps, self.out / "timing")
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

    def run(self, model, lr):
        n = name(model, lr)
        if any(r["run"] == n for r in self.rec["runs"]) or any(s["run"] == n for s in self.rec["skipped"]):
            return
        est = self.rec["estimates_s"][model]
        proj = budget_rule.projected(self.rec["used_s"], [], est, time.time())
        if proj > self.rec["cap_s"]:
            self.rec["skipped"].append({"run": n, "skipped": "budget rule", "projected_s": round(proj, 1)})
            self.save()
            return
        rc, dt, tail = self.execute(n, model, lr, self.steps, self.out)
        self.rec["runs"].append({"run": n, "model": model, "lr": lr, "returncode": rc, "seconds": dt, "estimate_s": est,
                                 "health": self.health(n), "tail": tail if rc else ""})
        self.save()
        print(n, rc, dt, "s", flush=True)

    def main(self):
        import torch
        env = {"torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
        try:
            import triton
            from mamba.ssm_triton import _launch_params
            env.update(triton=triton.__version__, kernel_launch_n16=_launch_params(16),
                       kernel_env={k: os.environ.get(k) for k in ("MAMBA_KERNEL_BD", "MAMBA_KERNEL_WARPS16")})
        except ImportError:
            env["triton"] = None
        self.rec.setdefault("environment", env)
        self.timing()
        for lr in LRS:
            self.run("transformer", lr)
        runs = analyze_a19.load(self.out, {r["run"]: r["health"] for r in self.rec["runs"]})
        lr = analyze_a19.best_lr(runs)
        self.rec["transformer_learnable_lr"] = lr
        if lr is not None:
            self.run("mamba", lr)
        runs = analyze_a19.load(self.out, {r["run"]: r["health"] for r in self.rec["runs"]})
        self.rec["decision"] = analyze_a19.decide(runs)
        self.rec["finished"] = True
        self.save()
        print("DONE used_s", self.rec["used_s"], self.rec["decision"]["decision"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("record")
    ap.add_argument("--cap-s", type=float, required=True)
    ap.add_argument("--dry", choices=["fake", "cpu"], default=None)
    a = ap.parse_args()
    Job(a.out, a.record, a.cap_s, a.dry).main()
