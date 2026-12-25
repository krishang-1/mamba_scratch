"""Plant bugs in scripts/run_a22.py and scripts/analyze_a22.py one at a time in scratch copies; run tests/test_run_a22.py and
tests/test_analyze_a22.py on each, one at a time.

    .venv\\Scripts\\python.exe scripts\\planted_bugs\\plant_a22.py . .venv\\Scripts\\python.exe
"""
import pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(sys.argv[1]).resolve(); PY = str(pathlib.Path(sys.argv[2]).resolve())
R, A = "scripts/run_a22.py", "scripts/analyze_a22.py"
BUGS = [
 (R, "budget without the 1.5 factor", "proj = self.wall_now() + budget_rule.WORST * est", "proj = self.wall_now() + est"),
 (R, "budget boundary exclusive", 'return proj <= self.rec["cap_s"], round(proj, 1)', 'return proj < self.rec["cap_s"], round(proj, 1)'),
 (R, "pair checked with the smaller estimate", "ok, proj = self.fits(max(est[m] for m in todo))", "ok, proj = self.fits(min(est[m] for m in todo))"),
 (R, "GPUs swapped", "lane=MODELS.index(jobs[i][1])", "lane=1 - MODELS.index(jobs[i][1])"),
 (R, "probe without the 16-pair condition", "est = self.probe() if arm16 else None", "est = self.probe()"),
 (R, "probe ratio not floored at 1", "ratio = max(1.0, wall / (WALL_2000_16[m] * self.probe_steps / 2000))", "ratio = wall / (WALL_2000_16[m] * self.probe_steps / 2000)"),
 (R, "probe check without room for a pair", "ok, proj = self.fits(PROBE_EST + max(EST_16.values()))", "ok, proj = self.fits(PROBE_EST)"),
 (R, "restart reruns the finished half", "todo = [m for m in MODELS if name(m, pairs, seed) not in done]",
  "todo = list(MODELS) if any(name(m, pairs, seed) not in done for m in MODELS) else []"),
 (R, "saved wall-clock ignored on restart", 'self.wall_before = self.rec.get("wall_s", 0.0)', "self.wall_before = 0.0"),
 (R, "64-pair estimates not scaled by the probe", "est[m] = round(EST_16[m] * ratio, 1)", "est[m] = EST_16[m]"),
 (A, "record health ignored", 'r["failed"] = True if h is None or h["failed"] else r["failed"]', 'r["failed"] = r["failed"]'),
 (A, "health looked up at the wrong rate", 'h = health.get(f"e4z_{m}_p{p}_lr0.003_s{s}")\n', 'h = health.get(f"e4z_{m}_p{p}_lr0.001_s{s}")\n'),
 (A, "token accuracy shown as sequence accuracy", "cells.append(f\"{r[m]['seq_acc'][s]:.3f} ({r[m]['token_acc'][s]:.3f})\"",
  "cells.append(f\"{r[m]['token_acc'][s]:.3f} ({r[m]['token_acc'][s]:.3f})\""),
 (A, "64 pairs dropped", "PAIRS = (16, 64)", "PAIRS = (16,)"),
]


def one(i, f, name, old, new, tmp):
    work = tmp / f"w{i}"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle", "data", "results"))
    p = work / f
    src = p.read_text()
    if src.count(old) != 1:
        return name, f"bad pattern ({src.count(old)} matches)"
    p.write_text(src.replace(old, new))
    r = subprocess.run([PY, "-m", "pytest", "tests/test_run_a22.py", "tests/test_analyze_a22.py", "-x", "-q", "-p", "no:cacheprovider"], cwd=work,
                       capture_output=True, text=True)
    shutil.rmtree(work, ignore_errors=True)
    return name, "caught" if r.returncode else "SURVIVED"


if __name__ == "__main__":
    tmp = pathlib.Path(tempfile.mkdtemp())
    res = []
    for i, (f, name, old, new) in enumerate(BUGS):
        res.append(one(i, f, name, old, new, tmp))
        print(f"{res[-1][1]:10s} {name}", flush=True)
    bad = [n for n, v in res if v != "caught"]
    print(f"\nplanted {len(BUGS)}, caught {len(BUGS) - len(bad)}, not caught {len(bad)}: {bad}")
