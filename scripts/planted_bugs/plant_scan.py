"""Plant one bug at a time in a scratch copy of the repo, run test_ssm_scan.py, report survivors."""
import shutil, subprocess, sys, pathlib, tempfile
ROOT = pathlib.Path(sys.argv[1]); PY = sys.argv[2]
BUGS = [
 ("doubling offset", "b[:, :-s] + b[:, s:]", "b[:, :-s] + b[:, s:] * 1.0001"),
 ("doubling a-b order swapped", "b = torch.cat([b[:, :s], a[:, s:] * b[:, :-s] + b[:, s:]], dim=1)\n        a = torch.cat", "a = torch.cat([a[:, :s], a[:, s:] * a[:, :-s]], dim=1)\n        b = torch.cat([b[:, :s], a[:, s:] * b[:, :-s] + b[:, s:]], dim=1)\n        a = torch.cat"),
 ("h0 dropped in scan", "return a * h0.unsqueeze(1) + b", "return b"),
 ("boundary state off by one chunk", "bounds.append(h)\n", "bounds.append(h if not bounds else bounds[-1])\n"),
 ("y missing D x", "+ D * xs[:, sl])", ")"),
 ("final state not carried", "h = hs[:, -1].clone()", "h = hs[:, 0].clone()"),
 ("lam reverse a shift missing", "a.flip(1)[:, :-1]], dim=1)", "a.flip(1)[:, :-1] * 0 + 1], dim=1)"),
 ("gh ignored", "lam = _linear_scan(a_rev, (gyc.unsqueeze(-1) * Cc.unsqueeze(2)).flip(1), gh).flip(1)", "lam = _linear_scan(a_rev, (gyc.unsqueeze(-1) * Cc.unsqueeze(2)).flip(1), torch.zeros_like(gh)).flip(1)"),
 ("chunk carry gh wrong", "gh = a[:, 0] * lam[:, 0]", "gh = lam[:, 0]"),
 ("dx drops D gy", "+ D_ * gyc", ""),
 ("dx sign", "dx[:, sl] = (lam * g", "dx[:, sl] = -(lam * g"),
 ("ddelta drops A a h", "A_ * a * h_prev + gprime", "gprime"),
 ("ddelta drops g' B x", "A_ * a * h_prev + gprime * Bx", "A_ * a * h_prev"),
 ("zoh gprime wrong", "gprime, p = a, dl", "gprime, p = 1.0, dl"),
 ("dA drops phi term", "p * Bx)).sum((0, 1))", "0 * Bx)).sum((0, 1))"),
 ("dA uses h instead of h_prev", "dl * a * h_prev + p", "dl * a * h + p"),
 ("dA phi wrong power", "dl * dl * _phi", "dl * _phi"),
 ("dA scaled by 0.5", "dA += (lam * (dl * a * h_prev + p * Bx)).sum((0, 1))", "dA += (lam * (dl * a * h_prev + p * Bx)).sum((0, 1)) * 0.5"),
 ("dB left uninitialised (empty_like never written)", "dB[:, sl] = (lam * g * xc.unsqueeze(-1)).sum(2)", "dB[:, sl] = (lam * g * xc.unsqueeze(-1)).sum(2) * 0 + dB[:, sl]"),
 ("dC uses h_prev", "dC[:, sl] = (gyc.unsqueeze(-1) * h).sum(2)", "dC[:, sl] = (gyc.unsqueeze(-1) * h_prev).sum(2)"),
 ("dD wrong", "dD = (gy * xs).sum((0, 1))", "dD = gy.sum((0, 1))"),
 ("dh0 returned as zeros", "dh0 = gh if ctx.has_h0 else None", "dh0 = a_dummy if False else (torch.zeros_like(gh) if ctx.has_h0 else None)"),
 ("phi series wrong coeff", "(k - 1) / math.factorial(k)", "k / math.factorial(k)"),
 ("phi switch inverted", "small = z.abs() < 0.2", "small = z.abs() > 0.2"),
 ("phi switch too low (cancels)", "small = z.abs() < 0.2", "small = z.abs() < 1e-9"),
 ("dA dropped", "grads = [dx, ddelta, dA,", "grads = [dx, ddelta, dA * 0,"),
 ("doubling stops a round early", "while s < K:", "while s < K // 2 + (K == 1):"),
 ("boundary state is a view (clone dropped)", "h = hs[:, -1].clone()", "h = hs[:, -1]"),
 ("double backward not blocked", "    @once_differentiable", "    "),
 ("needs_input_grad window shifted", "ctx.needs_input_grad[:6]", "ctx.needs_input_grad[1:7]"),
 ("dh0 gated on wrong flag", "ctx.needs_input_grad[6]", "ctx.needs_input_grad[5]"),
 ("phi series truncated to 3 terms (fp64 join)", "_PHI_TERMS = 13", "_PHI_TERMS = 6"),
 ("zoh gain wrong", "torch.expm1(delta * A) / A\n    raise", "torch.expm1(delta * A) / (A * 1.0 + 1e-3)\n    raise"),
 ("euler gain wrong", "if b_disc == \"euler\":\n        return delta", "if b_disc == \"euler\":\n        return delta * 0.5"),
 ("state kept in input dtype", "h = xs.new_zeros(b, d, A.shape[-1]) if h0 is None else h0.to(xs.dtype)", "h = xs.new_zeros(b, d, A.shape[-1]).half() if h0 is None else h0.to(xs.dtype)"),
 ("saves all states", "ctx.save_for_backward(x, delta, A, B, C, D, bounds)", "ctx.save_for_backward(x, delta, A, B, C, D, bounds, torch.exp(dl[..., None] * A))"),
 ("chunk arg ignored in backward", "t0 = c * chunk\n", "t0 = c * 64\n"),
 ("scan dtype fp16", "dtype = scan_dtype(x)\n        with", "dtype = x.dtype\n        with"),
]
# Mutants written and discarded because they change nothing observable (kept here so the count is auditable):
EQUIVALENT = [
 "'pass' appended after the doubling loop body (no-op)",
 "tuple rewrite of ctx.needs_input_grad guarded by `if False` (no-op)",
 "grads not cast back to input dtype (autograd casts returned grads itself)",
 "needs_input_grad ignored (autograd discards unneeded grads; only cost differs)",
 "last partial chunk: slice(t0, t0+chunk) instead of min(..., l) (Python slices clamp)",
 "autocast left enabled in forward (no matmul in the scan, so autocast changes nothing)",
]
tmp = pathlib.Path(tempfile.mkdtemp())
survivors = []
for name, old, new in BUGS:
    work = tmp / "w"
    if work.exists(): shutil.rmtree(work)
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs"))
    f = work / "mamba" / "ssm_scan.py"; src = f.read_text()
    if src.count(old) != 1:
        print(f"!! pattern for {name!r} matches {src.count(old)} times"); survivors.append(name + " (bad pattern)"); continue
    f.write_text(src.replace(old, new))
    r = subprocess.run([PY, "-m", "pytest", "tests/test_ssm_scan.py", "-x", "-q", "-p", "no:cacheprovider"], cwd=work, capture_output=True, text=True)
    caught = r.returncode != 0
    print(("caught   " if caught else "SURVIVED ") + name, flush=True)
    if not caught: survivors.append(name)
print(f"\n{len(EQUIVALENT)} equivalent mutants discarded (listed in file)")
print(f"planted {len(BUGS)}, survivors {len(survivors)}: {survivors}")
