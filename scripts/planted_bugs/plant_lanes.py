"""Plant bugs in mamba/ssm_lanes.py one at a time; run tests/test_ssm_lanes.py in a scratch copy."""
import shutil, subprocess, sys, pathlib, tempfile
ROOT = pathlib.Path(sys.argv[1]); PY = sys.argv[2]
BUGS = [
 ("bounds saved after step", "if t % chunk == 0:\n                    bounds[i, t // chunk, j] = h", "if t % chunk == 1:\n                    bounds[i, t // chunk, j] = h"),
 ("forward drops D x", "+ D[j] * x[i, t, j]\n            h_last", "\n            h_last"),
 ("forward h0 ignored", "h = torch.zeros(n, dtype=dtype) if h0 is None else h0[i, j].to(dtype)", "h = torch.zeros(n, dtype=dtype)"),
 ("scratch stores state after step", "scratch[k] = h\n                    dt", "dt"),
 ("carry ignores gh", "carry = gh[i, j].to(dtype) ", "carry = torch.zeros(n, dtype=dtype) "),
 ("carry without a", "carry = a * lam", "carry = lam"),
 ("lam without gy C", "lam = gyt * C[i, t] + carry", "lam = carry"),
 ("dx no D gy", "+ D[j] * gyt", ""),
 ("ddelta no A a h", "A[j] * a * h_prev + gp", "gp"),
 ("dA uses h_t", "dA_part[i, j] += lam * (dt * a * h_prev", "dA_part[i, j] += lam * (dt * a * h_t"),
 ("dA no phi term", "+ p * B[i, t] * xt)", "+ 0 * B[i, t] * xt)"),
 ("dB no g", "dB[i, t] += lam * g * xt", "dB[i, t] += lam * xt"),
 ("dC uses h_prev", "dC[i, t] += gyt * h_t", "dC[i, t] += gyt * h_prev"),
 ("dD wrong", "dD_part[i, j] += gyt * xt", "dD_part[i, j] += gyt"),
 ("dh0 from last chunk only", "dh0[i, j] = carry", "dh0[i, j] = gh[i, j]"),
 ("zoh gp wrong", "return torch.expm1(z) / A, a,", "return torch.expm1(z) / A, torch.ones_like(A),"),
 ("last partial chunk length ignored", "klen = min(chunk, l - t0)", "klen = chunk"),
 ("chunk order forward", "for c in reversed(range(bounds.shape[1])):", "for c in range(bounds.shape[1]):"),
]
tmp = pathlib.Path(tempfile.mkdtemp()); surv = []
for name, old, new in BUGS:
    work = tmp / "w"
    if work.exists(): shutil.rmtree(work)
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle"))
    f = work / "mamba" / "ssm_lanes.py"; src = f.read_text()
    if src.count(old) != 1:
        print(f"!! {name}: pattern matches {src.count(old)}"); surv.append(name + " (bad pattern)"); continue
    f.write_text(src.replace(old, new))
    r = subprocess.run([PY, "-m", "pytest", "tests/test_ssm_lanes.py", "-x", "-q", "-p", "no:cacheprovider"], cwd=work, capture_output=True, text=True)
    print(("caught   " if r.returncode else "SURVIVED ") + name, flush=True)
    if not r.returncode: surv.append(name)
print(f"\nplanted {len(BUGS)}, survivors {len(surv)}: {surv}")
