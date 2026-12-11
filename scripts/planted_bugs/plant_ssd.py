"""Plant bugs in mamba/ssd_ref.py one at a time; run tests/test_ssd_ref.py in a scratch copy."""
import shutil, subprocess, sys, pathlib, tempfile
ROOT = pathlib.Path(sys.argv[1]); PY = sys.argv[2]
BUGS = [
 ("recurrent: no dt in xt", "xt = dt[:, t, :, None] * x[:, t]", "xt = x[:, t]"),
 ("recurrent: D term dropped", "+ D[None, :, None] * x[:, t])\n    return torch.stack", ")\n    return torch.stack"),
 ("recurrent: decay uses dt only", "a = torch.exp(dt[:, t] * A)", "a = torch.exp(dt[:, t])"),
 ("mask: upper triangle kept", "torch.tril(torch.ones(q, q", "torch.triu(torch.ones(q, q"),
 ("mask: sum instead of difference", "diff = S[..., :, None] - S[..., None, :]", "diff = S[..., :, None] + S[..., None, :]"),
 ("quadratic: C and B swapped roles in scores", 'scores = torch.einsum("btn,bsn->bts", C, B)', 'scores = torch.einsum("btn,bsn->bts", C, C)'),
 ("quadratic: h0 term dropped", "    y = y + torch.einsum(\"bht,btn,bhnp->bthp\", torch.exp(S), C, H0)           # contribution of the initial state\n", ""),
 ("quadratic: final state decay wrong", "decay_to_end = torch.exp(S[..., -1:] - S)", "decay_to_end = torch.exp(S)"),
 ("quadratic: final state forgets h0 decay", "torch.exp(S[..., -1])[..., None, None] * H0 + torch.einsum(\"bhs,bsn,bshp->bhnp\", decay_to_end", "H0 + torch.einsum(\"bhs,bsn,bshp->bhnp\", decay_to_end"),
 ("chunked: carried state not used", "        y = y + torch.einsum(\"bht,btn,bhnp->bthp\", torch.exp(S), Cc, H)                              # carried state\n", ""),
 ("chunked: carried decay missing", "torch.exp(S), Cc, H)", "torch.ones_like(S), Cc, H)"),
 ("chunked: state update drops old state", "H = (torch.exp(S[..., -1])[..., None, None] * H\n             + ", "H = (\n             "),
 ("chunked: state update decay to chunk end wrong", "torch.exp(S[..., -1:] - S), Bc, xt)", "torch.exp(S), Bc, xt)"),
 ("chunked: D dropped", "ys.append(y + D[None, None, :, None] * xc)", "ys.append(y)"),
 ("chunked: chunks skip a step", "sl = slice(t0, t0 + chunk)", "sl = slice(t0, t0 + chunk - 1)"),
 ("chunked: no dt in xt", "xt = dtc[..., None] * xc", "xt = xc"),
]
tmp = pathlib.Path(tempfile.mkdtemp()); surv = []
for name, old, new in BUGS:
    work = tmp / "w"
    if work.exists(): shutil.rmtree(work)
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle"))
    f = work / "mamba" / "ssd_ref.py"; src = f.read_text()
    if src.count(old) != 1:
        print(f"!! {name}: pattern matches {src.count(old)}"); surv.append(name + " (bad pattern)"); continue
    f.write_text(src.replace(old, new))
    r = subprocess.run([PY, "-m", "pytest", "tests/test_ssd_ref.py", "-x", "-q", "-p", "no:cacheprovider"], cwd=work, capture_output=True, text=True)
    print(("caught   " if r.returncode else "SURVIVED ") + name, flush=True)
    if not r.returncode: surv.append(name)
print(f"\nplanted {len(BUGS)}, survivors {len(surv)}: {surv}")
