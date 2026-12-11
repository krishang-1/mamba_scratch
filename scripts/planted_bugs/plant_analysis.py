"""Plants one bug at a time in scripts/analyze_results.py and in eval_lengths / wilson_interval of mamba/eval.py (scratch copy); tests/test_analysis.py and tests/test_eval_lengths.py must fail each time.
    .venv\\Scripts\\python.exe scripts\\planted_bugs\\plant_analysis.py"""
import shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
F = "scripts/analyze_results.py"
E = "mamba/eval.py"
MUTANTS = [
    ("against needs only a negative mean", "or mean + half < 0:", "or mean < 0:"),
    ("supported without the interval", "and mean - half > 0:", "and mean > 0:"),
    ("Mamba threshold 0.9 -> 0.8", "any(v < 0.9 for v in m_vals.values())", "any(v < 0.8 for v in m_vals.values())"),
    ("better lr picks the worst", "best = max(mean, key=mean.get)", "best = min(mean, key=mean.get)"),
    ("tie window 0.01 -> 0.5", "if mean[best] - mean[lr] < 0.01]", "if mean[best] - mean[lr] < 0.5]"),
    ("tie-break by highest loss", "min(close, key=lambda lr: loss[lr])", "max(close, key=lambda lr: loss[lr])"),
    ("paired difference reversed", "paired_diff_ci(m_vals, t_vals)", "paired_diff_ci(t_vals, m_vals)"),
    ("both-failed uses any", "if all(acc(r, 256) <= 0.15 for r in list(M.values()) + list(T.values())):", "if any(acc(r, 256) <= 0.15 for r in list(M.values()) + list(T.values())):"),
    ("C2 threshold 0.9 -> 0.5", "if all(v >= 0.9 for v in sa.values()):", "if all(v >= 0.5 for v in sa.values()):"),
    ("C2 accepts 2 seeds", "if len(sa) < 3:", "if len(sa) < 2:"),
    ("L=256 accuracy read at 512", "mean = {lr: sum(acc(r, 256) for r in s.values()) / len(s) for lr, s in cells.items()}", "mean = {lr: sum(acc(r, 512) for r in s.values()) / len(s) for lr, s in cells.items()}"),
]
EVAL_MUTANTS = [
    ("whole batches rounded down", "nb = -(-n_min // bs)", "nb = n_min // bs"),
    ("wilson z 1.96 -> 1.64", "z: float = 1.96", "z: float = 1.64"),
    ("batch ignores the token budget", "bs, batch_at = max(1, min(max_batch, token_budget // L)), make_task(L)", "bs, batch_at = max_batch, make_task(L)"),
    ("interval from token counts of the wrong size", "right = round(r[\"seq_acc\"] * n)", "right = round(r[\"seq_acc\"] * n) // 2"),
    ("n_seq off by one batch", "n = bs * nb", "n = bs * (nb + 1)"),
]
survivors = 0
for what, old, new, F_ in [(w, o, n, E) for w, o, n in EVAL_MUTANTS] + [(w, o, n, F) for w, o, n in MUTANTS]:
    with tempfile.TemporaryDirectory() as tmp:
        for d in ("scripts", "tests", "mamba"):
            shutil.copytree(ROOT / d, Path(tmp) / d, ignore=shutil.ignore_patterns("__pycache__", "planted_bugs"))
        shutil.copy(ROOT / "pyproject.toml", tmp)
        f = Path(tmp) / F_
        text = f.read_bytes().decode().replace("\r\n", "\n")
        if text.count(old) != 1:
            print(f"SKIP {what}: pattern found {text.count(old)} times"); survivors += 1; continue
        f.write_bytes(text.replace(old, new).encode())
        r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_analysis.py", "tests/test_eval_lengths.py", "-q", "-x"], cwd=tmp, capture_output=True, text=True)
        survivors += r.returncode == 0
        print("caught  " if r.returncode else "SURVIVED", what)
print("survivors:", survivors, "of", len(MUTANTS) + len(EVAL_MUTANTS))
