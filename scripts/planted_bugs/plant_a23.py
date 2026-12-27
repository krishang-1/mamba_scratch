"""Plant bugs in scripts/a23_run.py, scripts/run_a23.py and scripts/analyze_a23.py one at a time in scratch copies; run
tests/test_a23_run.py, tests/test_run_a23.py and tests/test_analyze_a23.py on each, one at a time.

    .venv\\Scripts\\python.exe scripts\\planted_bugs\\plant_a23.py . .venv\\Scripts\\python.exe [RECORD.json]
"""
import json, pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(sys.argv[1]).resolve(); PY = str(pathlib.Path(sys.argv[2]).resolve())
W, R, A = "scripts/a23_run.py", "scripts/run_a23.py", "scripts/analyze_a23.py"
# Equivalent mutants: planted and run like the others, but expected to survive (they change no behaviour). "chunk overshoots the step
# count" (stop_at=done + chunk) is equivalent because train() clips stop_at to cfg.steps (mamba/train.py); found in the run of 2026-12-25.
EQUIVALENT = {"chunk overshoots the step count"}
BUGS = [
 (W, "early stop at one eval", "return len(check_accs) >= STOP_TIMES and all(a >= STOP_AT for a in check_accs[-STOP_TIMES:])",
  "return len(check_accs) >= 1 and all(a >= STOP_AT for a in check_accs[-1:])"),
 (W, "early stop on any two evals", "all(a >= STOP_AT for a in check_accs[-STOP_TIMES:])", "sum(a >= STOP_AT for a in check_accs) >= STOP_TIMES"),
 (W, "early stop threshold exclusive", "all(a >= STOP_AT for a in", "all(a > STOP_AT for a in"),
 (W, "evals after the checkpoint counted", 'if "eval_seq_acc" in e and e["step"] <= upto]', 'if "eval_seq_acc" in e]'),
 (W, "resume restarts from step 0", "        done = ckpt_step(d)                                          # a checkpoint", "        done = 0  # "),
 (W, "chunk overshoots the step count", "stop_at=min(done + chunk, steps), device=device)", "stop_at=done + chunk, device=device)"),
 (W, "scored eval on the check set", 'scored = evaluate(model, lambda i: make("eval", i), SCORED_BATCHES, device, amp)',
  'scored = evaluate(model, lambda i: make("eval", i), CHECK_BATCHES, device, amp)'),
 (W, "check eval on the training split", "make = lambda split, i: zoology_mqar_batch(task, BATCH, seed, split, i)",
  'make = lambda split, i: zoology_mqar_batch(task, BATCH, seed, "train", i)'),
 (W, "wrong learning rate", "LR, PAIRS, STEPS, CHUNK = 3e-3, 16, 90_000, 2500", "LR, PAIRS, STEPS, CHUNK = 1e-3, 16, 90_000, 2500"),
 (W, "deadline ignored", "if deadline is not None and time.time() + 1.5 * last > deadline:", "if False:"),
 (W, "weight decay dropped", "lr=LR, weight_decay=0.1,", "lr=LR, weight_decay=0.0,"),
 (R, "budget without the 1.5 factor", "total = self.prev_charge + self.wall() + budget_rule.WORST * rem", "total = self.prev_charge + self.wall() + rem"),
 (R, "estimate always at K", "rem = self.est[model][str(max(c, 1))]", "rem = self.est[model][str(self.k)]"),
 (R, "finished runs counted for concurrency", 'get("status") not in ("done", "crashed")\n', 'get("status") not in ("crashed",)\n'),
 (R, "budget boundary exclusive", "if total > self.cap_total:", "if total >= self.cap_total:"),
 (R, "earlier sessions not charged", 'self.prev_charge = sum(s["wall_s"] + SESSION_ALLOW_S for s in self.rec["sessions"])', "self.prev_charge = 0.0"),
 (R, "GPUs swapped", '"CUDA_VISIBLE_DEVICES": str(MODELS.index(model))', '"CUDA_VISIBLE_DEVICES": str(1 - MODELS.index(model))'),
 (R, "k + 1 runs per GPU", "while not self.stopped and len(threads[g]) < self.k:", "while not self.stopped and len(threads[g]) <= self.k:"),
 (R, "crashed runs rerun", 'not in ("done", "crashed", "running")', 'not in ("done", "running")'),
 (R, "lost runs not resumed", 'if r.get("status") == "running":            # lost with the previous session\n                r["status"] = "cut"',
  'if r.get("status") == "running":            # lost with the previous session\n                r["status"] = "crashed"'),
 (R, "queue not interleaved", "return [(m, s) for s in range(FIRST_SEED, FIRST_SEED + n) for m in MODELS]",
  "return [(m, s) for m in MODELS for s in range(FIRST_SEED, FIRST_SEED + n)]"),
 (R, "deadline ignored when starting", '        if time.time() >= self.deadline:\n            return False, "deadline"\n', ""),
 (A, "learned threshold 0.99", "LEARNED_AT, ALPHA = 0.9, 0.05", "LEARNED_AT, ALPHA = 0.99, 0.05"),
 (A, "early stop not counted as learned", 'return summary.get("early_stopped_at") is not None or summary["seq_acc"] >= LEARNED_AT', 'return summary["seq_acc"] >= LEARNED_AT'),
 (A, "Fisher one-sided", "return min(1.0, sum(p for p in (hyper(x, r1, r2, c1) for x in range(lo, hi + 1)) if p <= p0 * (1 + 1e-7)))",
  "return min(1.0, sum(hyper(x, r1, r2, c1) for x in range(a, hi + 1)))"),
 (A, "Clopper-Pearson at alpha, not alpha/2", "upper = 1.0 if x == n else solve(lambda p: alpha / 2 - binom_cdf(x, n, p))",
  "upper = 1.0 if x == n else solve(lambda p: alpha - binom_cdf(x, n, p))"),
 (A, "unhealthy runs allowed", 'if h["failed"]:\n                problems.append', 'if False:\n                problems.append'),
 (A, "resolved at twice alpha", '("resolved: the success rates differ" if p < ALPHA else', '("resolved: the success rates differ" if p < 2 * ALPHA else'),
]


def one(i, f, name, old, new, tmp):
    work = tmp / f"w{i}"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle", "data", "results"))
    p = work / f
    src = p.read_text()
    if src.count(old) != 1:
        return name, f"bad pattern ({src.count(old)} matches)"
    p.write_text(src.replace(old, new))
    own = {W: "tests/test_a23_run.py", R: "tests/test_run_a23.py", A: "tests/test_analyze_a23.py"}[f]       # its own tests first; -x stops at a failure
    files = [own] + [t for t in ("tests/test_a23_run.py", "tests/test_run_a23.py", "tests/test_analyze_a23.py") if t != own]
    try:
        r = subprocess.run([PY, "-m", "pytest", *files, "-x", "-q", "-p", "no:cacheprovider"], cwd=work, capture_output=True, text=True, timeout=900)
        verdict = "caught" if r.returncode else "SURVIVED"
    except subprocess.TimeoutExpired:                                 # a bug that makes a run loop forever is seen (the tests never finish)
        verdict = "caught (hang, 900 s)"
    shutil.rmtree(work, ignore_errors=True)
    return name, verdict


if __name__ == "__main__":
    tmp = pathlib.Path(tempfile.mkdtemp())
    res = []
    for i, (f, name, old, new) in enumerate(BUGS):
        res.append(one(i, f, name, old, new, tmp))
        print(f"{res[-1][1]:10s} {name}", flush=True)
    bad = [n for n, v in res if not v.startswith("caught") and n not in EQUIVALENT]
    caught_equivalent = [n for n, v in res if v.startswith("caught") and n in EQUIVALENT]
    real = len(BUGS) - len(EQUIVALENT)
    print(f"\nplanted {len(BUGS)} ({len(EQUIVALENT)} equivalent); of the {real} that change behaviour, caught {real - len(bad)}, not caught {len(bad)}: {bad}")
    if caught_equivalent:
        print(f"equivalent mutants that a test failed on (look at them): {caught_equivalent}")
    if len(sys.argv) > 3:                                              # optional: a json record
        pathlib.Path(sys.argv[3]).write_text(json.dumps({"planted": len(BUGS), "equivalent": sorted(EQUIVALENT), "results": res, "not_caught": bad}, indent=1))
    sys.exit(1 if bad else 0)
