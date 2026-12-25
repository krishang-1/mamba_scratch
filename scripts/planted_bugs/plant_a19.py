"""Plant bugs in scripts/analyze_a19.py and scripts/run_a19.py one at a time in scratch copies; run tests/test_analyze_a19.py on each (4 in parallel).

    .venv\\Scripts\\python.exe scripts\\planted_bugs\\plant_a19.py . .venv\\Scripts\\python.exe [WORKERS, default 4]
"""
import concurrent.futures, pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(sys.argv[1]).resolve(); PY = str(pathlib.Path(sys.argv[2]).resolve())
A, R = "scripts/analyze_a19.py", "scripts/run_a19.py"
BUGS = [
 (A, "threshold exclusive", 'and r["seq_acc"] >= THRESHOLD]', 'and r["seq_acc"] > THRESHOLD]'),
 (A, "failed runs counted", 'if r["model"] == "transformer" and not r["failed"] and', 'if r["model"] == "transformer" and'),
 (A, "tie goes to the higher rate", '(-r["seq_acc"], -r["token_acc"], r["lr"])', '(-r["seq_acc"], -r["token_acc"], -r["lr"])'),
 (A, "token-accuracy tie-break dropped", '(-r["seq_acc"], -r["token_acc"], r["lr"])', '(-r["seq_acc"], r["lr"])'),
 (A, "Mamba reading threshold exclusive", 'elif mamba[0]["seq_acc"] >= THRESHOLD:', 'elif mamba[0]["seq_acc"] > THRESHOLD:'),
 (A, "Mamba at any rate counts", 'mamba = [r for r in runs if r["model"] == "mamba" and r["lr"] == lr]', 'mamba = [r for r in runs if r["model"] == "mamba"]'),
 (A, "record health ignored", 'failed = given["failed"] if given else', 'failed = False if given else'),
 (A, "seed not checked in names", 'p16_lr([0-9.e+-]+)_s0$")', 'p16_lr([0-9.e+-]+)_s\\d+$")'),
 (R, "Mamba always run", "        if lr is not None:\n", "        lr = lr or 1e-3\n        if True:\n"),
 (R, "used time not in the budget", 'budget_rule.projected(self.rec["used_s"], [], est', 'budget_rule.projected(0.0, [], est'),
 (R, "cut run's time not counted", 'self.rec["used_s"] = round(self.rec["used_s"] + secs, 1)', 'pass'),
 (R, "estimate not scaled to 3 x steps", "round(3 * s * r, 1)", "round(s * r, 1)"),
 (R, "speed ratio may fall below 1", "r = max(1.0, wall / ref)", "r = wall / ref"),
 (R, "finished runs repeated on restart", 'if any(r["run"] == n for r in self.rec["runs"])', 'if False'),
 (R, "timing run not counted as used", '            self.rec["used_s"] = round(self.rec["used_s"] + dt, 1)\n', '            self.rec["used_s"] = round(self.rec["used_s"] + (0 if label == "timing" else dt), 1)\n'),
 (R, "rates out of order", "LRS = (3e-4, 1e-3, 3e-3)", "LRS = (1e-3, 3e-4, 3e-3)"),
 (R, "wall cap counts GPU seconds", "return self.wall_now(lane) + budget_rule.WORST * est", "return self.rec[\"used_s\"] + budget_rule.WORST * est"),
 (R, "wall cap without the worst case", "return self.wall_now(lane) + budget_rule.WORST * est", "return self.wall_now(lane) + est"),
 (R, "earlier sessions' wall-clock dropped", 'self.wall_before = self.rec.get("wall_s", 0.0)', "self.wall_before = 0.0"),
 (R, "third rate always on GPU 1", "g = min((0, 1), key=lambda k: (self.clock[k], k))", "g = 1"),
 (R, "first two rates swapped between GPUs", 'self.run("transformer", LRS[g], g)', 'self.run("transformer", LRS[1 - g], g)'),
 (R, "every run on GPU 0", '"CUDA_VISIBLE_DEVICES": str(lane)', '"CUDA_VISIBLE_DEVICES": "0"'),
 (R, "lane clock not advanced", "                self.clock[lane] += dt", "                pass"),
]


def one(i, f, name, old, new, tmp):
    work = tmp / f"w{i}"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle", "data", "results"))
    p = work / f
    src = p.read_text()
    if src.count(old) != 1:
        return name, f"bad pattern ({src.count(old)} matches)"
    p.write_text(src.replace(old, new))
    r = subprocess.run([PY, "-m", "pytest", "tests/test_analyze_a19.py", "-x", "-q", "-p", "no:cacheprovider"], cwd=work, capture_output=True, text=True)
    shutil.rmtree(work, ignore_errors=True)
    return name, "caught" if r.returncode else "SURVIVED"


if __name__ == "__main__":
    tmp = pathlib.Path(tempfile.mkdtemp())
    with concurrent.futures.ThreadPoolExecutor(int(sys.argv[3]) if len(sys.argv) > 3 else 4) as ex:
        res = list(ex.map(lambda a: one(a[0], *a[1], tmp), enumerate(BUGS)))
    for name, verdict in res:
        print(f"{verdict:10s} {name}")
    bad = [n for n, v in res if v != "caught"]
    print(f"\nplanted {len(BUGS)}, caught {len(BUGS) - len(bad)}, not caught {len(bad)}: {bad}")
