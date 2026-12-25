"""Plant bugs in mamba/ssd_spec.py one at a time in scratch copies; run tests/test_ssd_spec.py on each (4 in parallel).

    .venv\\Scripts\\python.exe scripts\\planted_bugs\\plant_ssd_spec.py . .venv\\Scripts\\python.exe
"""
import concurrent.futures, pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(sys.argv[1]).resolve(); PY = str(pathlib.Path(sys.argv[2]).resolve())
BUGS = [
 ("adjoint decays by the next chunk's T", "e = torch.exp(T[:, :, c])[..., None, None]\n        Lam[c]", "e = torch.exp(T[:, :, min(c + 1, nc - 1)])[..., None, None]\n        Lam[c]"),
 ("gZ_c taken as Lam_c", "Hin, Lam[:, 1:])", "Hin, Lam[:, :-1])"),
 ("dT pairs H_in,c+1 with Lam_c+1", "(e * Hin[:, c] * Lam[c + 1])", "(e * Hin[:, c + 1] * Lam[c + 1])"),
 ("R of the last chunk dropped", "Lam[c] = R[:, c] + e * Lam[c + 1]", "Lam[c] = (R[:, c] if c < nc - 1 else 0) + e * Lam[c + 1]"),
 ("gH ignored", "Lam[nc] = gH", "Lam[nc] = torch.zeros_like(gH)"),
 ("dS column sums added", "dS = P.sum(-1) - P.sum(-2)", "dS = P.sum(-1) + P.sum(-2)"),
 ("chunk-state dS sign", "return dxt, dB, dC, dS - q, q.sum(-1)", "return dxt, dB, dC, dS + q, q.sum(-1)"),
 ("inter-chunk dT not added", "dS[..., -1] += dT + dTq", "dS[..., -1] += dTq"),
 ("chunk-state dT not added", "dS[..., -1] += dT + dTq", "dS[..., -1] += dT"),
 ("forward cumsum in place of reverse", "torch.flip(torch.cumsum(torch.flip(dS, [-1]), -1), [-1])", "torch.cumsum(dS, -1)"),
 ("ddt drops x . dxt", "ddt = A * dU + (xc * dxt).sum(-1)", "ddt = A * dU"),
 ("dx drops D G", "dx = dtc[..., None] * dxt + D[:, None] * Gc", "dx = dtc[..., None] * dxt"),
 ("carried-state dC dropped", "    dC = dC + torch.einsum(\"bhct,bcthp,bchnp->bcthn\", eS, Gc, Hc)\n", ""),
 ("carried-state dS without exp(S)", "dS = dS + eS * torch.einsum", "dS = dS + torch.einsum"),
 ("chunk-state dB with exp(S) for w", "torch.einsum(\"bhcs,bcshp,bchnp->bcshn\", w, xt, gZ)", "torch.einsum(\"bhcs,bcshp,bchnp->bcshn\", eS, xt, gZ)"),
 ("chunk-state dxt dropped", "    dxt = dxt + torch.einsum(\"bhcs,bcsn,bchnp->bcshp\", w, Bc, gZ)\n", ""),
 ("intra dxt uses M without C B^T", "torch.einsum(\"bhcts,bcthp->bcshp\", M * CB, Gc)", "torch.einsum(\"bhcts,bcthp->bcshp\", M, Gc)"),
 ("intra dC uses C for B", "torch.einsum(\"bhcts,bcsn->bcthn\", Pm, Bc)", "torch.einsum(\"bhcts,bcsn->bcthn\", Pm, Cc)"),
 ("R without exp(S)", "torch.einsum(\"bcqn,bhcq,bcqhp->bchnp\", Cc, torch.exp(S), Gc)", "torch.einsum(\"bcqn,bcqhp->bchnp\", Cc, Gc)"),
 ("dA without dt", "(dtc * dU).sum((0, 1, 2))", "dU.sum((0, 1, 2))"),
 ("dD without x", "(Gc * xc).sum((0, 1, 2, 4))", "Gc.sum((0, 1, 2, 4))"),
 ("dh0 = Lam_1", "return dx, ddt, dA, dB, dC, dD, Lam[:, 0]", "return dx, ddt, dA, dB, dC, dD, Lam[:, 1]"),
 ("dB of head 0 only", "dB = dB.sum(3).reshape", "dB = dB[:, :, :, 0].reshape"),
 ("forward state pass without decay", "H.append(torch.exp(T[:, :, c])[..., None, None] * H[-1] + Z[:, c])", "H.append(H[-1] + Z[:, c])"),
 ("intra dB transposed (Pm for Pm^T)", "torch.einsum(\"bhcts,bctn->bcshn\", Pm, Cc)", "torch.einsum(\"bhcts,bcsn->bcthn\", Pm, Cc)"),
]


def one(i, name, old, new, tmp):
    work = tmp / f"w{i}"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle", "data", "results"))
    f = work / "mamba" / "ssd_spec.py"
    src = f.read_text()
    if src.count(old) != 1:
        return name, f"bad pattern ({src.count(old)} matches)"
    f.write_text(src.replace(old, new))
    r = subprocess.run([PY, "-m", "pytest", "tests/test_ssd_spec.py", "-x", "-q", "-p", "no:cacheprovider"], cwd=work, capture_output=True, text=True)
    shutil.rmtree(work, ignore_errors=True)
    return name, "caught" if r.returncode else "SURVIVED"


if __name__ == "__main__":
    tmp = pathlib.Path(tempfile.mkdtemp())
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda a: one(a[0], *a[1], tmp), enumerate(BUGS)))
    for name, verdict in res:
        print(f"{verdict:10s} {name}")
    bad = [n for n, v in res if v != "caught"]
    print(f"\nplanted {len(BUGS)}, caught {len(BUGS) - len(bad)}, not caught {len(bad)}: {bad}")
