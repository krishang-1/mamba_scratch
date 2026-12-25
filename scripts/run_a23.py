"""Amendment 23 driver: how often each model learns MQAR at 16 pairs (Zoology format, lr 3e-3, up to 90,000 steps, early stop), N fresh
seeds per model (4 to 3 + N), on Kaggle's two T4s with K runs packed on each GPU, across several sessions.

    python scripts/run_a23.py OUT_DIR RECORD_JSON --n N --k K --est EST_JSON --cap-total-s C --session-cap-s C
                              [--deadline EPOCH_S] [--dry fake|cpu]

Placement: Mamba runs on GPU 0 and transformer runs on GPU 1 (the packing probe measured K copies of one model per GPU), K at a time each.
Queue: the interleaved order M4, T4, M5, T5, ...; a free slot on a GPU takes the first queued run of its model.
Budget (Amendment 18's rule in Amendment 21a's wall-clock form, over all sessions; Kaggle charges each session's wall-clock): a run starts
only if   charge of the earlier sessions + this session's wall-clock so far + 1.5 x the run's remaining estimate  <=  --cap-total-s.
The estimate is the time of a full 90,000-step run measured with c runs of that model on the GPU (block 1's probe; EST_JSON is
{model: {c: seconds}}), with c = min(K, the runs of that model running or still queued, this one included): that count can only fall
after the run starts, so the bound holds; scaled by the fraction of steps left for a resumed run.
The first run that fails the check stops the queue for the session: no further run of either model starts (the queue order keeps the two
models' counts close). A run need not finish within its session: it stops at a checkpoint before the session's deadline and resumes later.
Each session's charge is its driver wall-clock plus SESSION_ALLOW_S (start-up outside the driver; an allowance, not measured).
The session's deadline is min(--deadline, driver start + --session-cap-s): no run starts after it, and runs stop at a
checkpoint before it (a23_run.py exits with code 3, "cut"); a cut run, or one cut by a lost session, resumes in the next session from its checkpoint. A run that crashes counts as failed and is not rerun.
RECORD_JSON is rewritten after every event and every 60 s. --dry fake: fake runs (A23_FAKE_SECONDS real seconds each; A23_FAKE_ACC and A23_FAKE_RC,
JSON {run name: seq_acc or exit code}, defaults 0.95 and 0); --dry cpu: tiny real runs. Both only test this logic.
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
import run_a22

MODELS = ("mamba", "transformer")                     # GPU 0, GPU 1
STEPS = 90_000
SESSION_ALLOW_S = 180.0
FIRST_SEED = 4


def name(model, seed):
    return f"e4z_{model}_p16_lr0.003_s{seed}"


def queue(n):
    """The interleaved order M4, T4, M5, T5, ...: (model, seed)."""
    return [(m, s) for s in range(FIRST_SEED, FIRST_SEED + n) for m in MODELS]


class Driver:
    def __init__(self, out, record, n, k, est, cap_total, session_cap, deadline=None, dry=None):
        self.out, self.path, self.n, self.k, self.est, self.dry = pathlib.Path(out), pathlib.Path(record), n, k, est, dry
        self.cap_total = cap_total
        self.deadline = min(x for x in (deadline, time.time() + session_cap) if x is not None)
        self.out.mkdir(parents=True, exist_ok=True)
        self.rec = json.loads(self.path.read_text()) if self.path.exists() else {"runs": {}, "sessions": []}
        for s in self.rec["sessions"]:
            s.pop("in_progress", None)                  # a session that was cut: its runs resume from their checkpoints
        self.prev_charge = sum(s["wall_s"] + SESSION_ALLOW_S for s in self.rec["sessions"])
        self.session = {"start_epoch": time.time(), "wall_s": 0.0, "started": [], "cut": [], "budget_stop": None, "n": n, "k": k, "estimates_s": est,
                        "cap_total_s": cap_total, "session_cap_s": session_cap}
        self.rec["sessions"].append(self.session)
        self.session["deadline_epoch"] = round(self.deadline, 1)
        self.t0 = time.time()
        self.lock = threading.RLock()
        self.stopped = False                              # the queue stopped in this session (budget, deadline)

    def wall(self):
        return time.time() - self.t0

    def save(self):
        with self.lock:
            self.session["wall_s"] = round(self.wall(), 1)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(self.rec, indent=1))
            tmp.replace(self.path)

    def steps_done(self, model, seed):
        """Steps of the run's last checkpoint (0 if none): what a resumed run does not repeat."""
        p = self.out / name(model, seed) / "ckpt.pt"
        if self.dry == "fake" or not p.exists():
            return 0
        import torch
        return torch.load(p, map_location="cpu", weights_only=False)["step"]

    def check(self, model, seed):
        """(ok, why): the session's deadline, then the budget rule over all sessions."""
        c = min(self.k, sum(1 for m, s in queue(self.n) if m == model and self.rec["runs"].get(name(m, s), {}).get("status") not in ("done", "crashed")
                            and not (name(m, s) in self.session["cut"])))
        rem = self.est[model][str(max(c, 1))] * (1 - self.steps_done(model, seed) / STEPS)
        total = self.prev_charge + self.wall() + budget_rule.WORST * rem
        if time.time() >= self.deadline:
            return False, "deadline"
        if total > self.cap_total:
            return False, f"budget rule: projected {total:.1f} s > {self.cap_total} s"
        return True, ""

    def command(self, model, seed):
        if self.dry == "fake":
            n = name(model, seed)
            acc = json.loads(os.environ.get("A23_FAKE_ACC", "{}")).get(n, 0.95)
            rc = json.loads(os.environ.get("A23_FAKE_RC", "{}")).get(n, 0)
            body = ("import os,json,sys,time; d=sys.argv[1]; os.makedirs(d, exist_ok=True); t=time.time(); time.sleep(%r); "
                    "open(d+'/metrics.jsonl','w').write(json.dumps({'step':100,'wall_s':1.0,'loss':0.5,'grad_norm':1.0,'loss_scale':65536.0})+'\\n'); "
                    "%s; open(d+'/summary.json','w').write(json.dumps({'seq_acc':%r,'token_acc':%r,'cuda_visible':os.environ.get('CUDA_VISIBLE_DEVICES'),'t0':t,'t1':time.time()}))"
                    % (float(os.environ.get("A23_FAKE_SECONDS", "0.3")), f"sys.exit({rc})" if rc else "pass", acc, acc))
            return [sys.executable, "-c", body, str(self.out / n)]
        c = [sys.executable, str(ROOT / "scripts" / "a23_run.py"), "--model", model, "--seed", str(seed), "--out", str(self.out)]
        c += ["--deadline", str(self.deadline)]
        return c + (["--device", "cpu", "--scan", "fast", "--steps", "40", "--chunk", "20"] if self.dry == "cpu" else [])

    def todo(self):
        """Queue entries to start: never started, or cut or lost in an earlier session (a run cut in this session ran into its deadline)."""
        return [(m, s) for m, s in queue(self.n) if self.rec["runs"].get(name(m, s), {}).get("status") not in ("done", "crashed", "running")
                and name(m, s) not in self.session["cut"]]

    def start(self, model, seed):
        n = name(model, seed)
        r = self.rec["runs"].setdefault(n, {"model": model, "seed": seed, "gpu": MODELS.index(model), "seconds": 0.0, "sessions": []})
        r["status"] = "running"
        r["sessions"].append(len(self.rec["sessions"]) - 1)
        self.session["started"].append(n)
        self.save()
        t0 = time.time()
        p = subprocess.Popen(self.command(model, seed), cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             env={**os.environ, "PYTHONPATH": str(ROOT), "CUDA_VISIBLE_DEVICES": str(MODELS.index(model))})

        def wait():
            tail = p.communicate()[0][-1500:]
            with self.lock:
                r["seconds"] = round(r["seconds"] + time.time() - t0, 1)
                if p.returncode == 0:
                    r["status"], r["health"] = "done", run_a22.health(self.out / n)
                elif p.returncode == 3:
                    r["status"] = "cut"
                    self.session["cut"].append(n)
                else:
                    r["status"], r["tail"], r["health"] = "crashed", tail, {"failed": True, "reasons": [f"return code {p.returncode}"]}
                print(n, r["status"], r["seconds"], "s", flush=True)
                self.save()
        th = threading.Thread(target=wait)
        th.start()
        return th

    def main(self):
        self.rec.setdefault("environment", run_a22.environment())
        for r in self.rec["runs"].values():
            if r.get("status") == "running":            # lost with the previous session
                r["status"] = "cut"
        self.save()
        beat = threading.Event()
        threading.Thread(target=lambda: [self.save() for _ in iter(lambda: beat.wait(60), True)], daemon=True).start()
        threads = {0: [], 1: []}
        while True:
            with self.lock:
                for g in (0, 1):
                    threads[g] = [t for t in threads[g] if t.is_alive()]
                pending = self.todo()
                for g, m in enumerate(MODELS):
                    while not self.stopped and len(threads[g]) < self.k:
                        nxt = next(((mm, s) for mm, s in pending if mm == m), None)
                        if nxt is None:
                            break
                        ok, why = self.check(*nxt)
                        if not ok:
                            self.stopped = True
                            self.session["budget_stop"] = {"run": name(*nxt), "why": why, "wall_s": round(self.wall(), 1)}
                            self.save()
                            break
                        threads[g].append(self.start(*nxt))
                        pending = self.todo()
                    if self.stopped:
                        break
            if not any(threads.values()) and (self.stopped or not self.todo()):
                break
            time.sleep(0.05 if self.dry else 5)
        beat.set()
        self.save()
        done = [n for n, r in self.rec["runs"].items() if r["status"] == "done"]
        print("SESSION DONE wall_s", self.session["wall_s"], "done", len(done), "of", 2 * self.n, "stop", self.session["budget_stop"], flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("record")
    ap.add_argument("--n", type=int, required=True)
    ap.add_argument("--k", type=int, required=True)
    ap.add_argument("--est", required=True, help='JSON {model: {"1": s, ..., "K": s}}')
    ap.add_argument("--cap-total-s", type=float, required=True)
    ap.add_argument("--session-cap-s", type=float, required=True)
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--dry", choices=["fake", "cpu"])
    a = ap.parse_args()
    Driver(a.out, a.record, a.n, a.k, json.loads(a.est), a.cap_total_s, a.session_cap_s, a.deadline, a.dry).main()
