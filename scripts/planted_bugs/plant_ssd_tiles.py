"""Plant bugs in the tiled CPU mirror (mamba/ssd_spec.py tiled_forward / tiled_backward) one at a time in scratch copies; run the tiled tests of
tests/test_ssd_spec.py on each, one process at a time.

    .venv\\Scripts\\python.exe scripts\\planted_bugs\\plant_ssd_tiles.py . .venv\\Scripts\\python.exe
"""
import pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(sys.argv[1]).resolve(); PY = str(pathlib.Path(sys.argv[2]).resolve())
BUGS = [
 ("F1 only the first row block", "                    for i in range(NI):                                                  # F1", "                    for i in range(1):                                                  # F1"),
 ("F3 diagonal block skipped", "for k in range(i + 1):                                           # F3", "for k in range(i):                                           # F3"),
 ("mask on block-local indices", "    t = torch.arange(len(Si)) + i0\n    s = torch.arange(len(Sk)) + k0", "    t = torch.arange(len(Si))\n    s = torch.arange(len(Sk))"),
 ("mask drops the diagonal", "t[:, None] >= s[None, :]", "t[:, None] > s[None, :]"),
 ("B1 R without exp(S)", "R[pb, c, hh, :, pj] += (torch.exp(S[pb, hh, c, i * bq:(i + 1) * bq])[:, None] * C[pb, r]).T", "R[pb, c, hh, :, pj] += (C[pb, r]).T"),
 ("B3r diagonal block skipped", "                        for k in range(i + 1):\n                            rk", "                        for k in range(i):\n                            rk"),
 ("B3r carried-state dC dropped", "dC += torch.exp(Si)[:, None] * GH", "dC += 0 * GH"),
 ("B3r carried-state dS dropped", "dS += torch.exp(Si) * (GH * Ci).sum(1)", "dS += 0"),
 ("B3c row blocks from k + 1", "for i in range(k, NI):", "for i in range(k + 1, NI):"),
 ("B3c column sums with the wrong sign", "dS -= torch.where(_below(i * bq, k * bq, bq), Pm * CB, 0.0).sum(0)", "dS += torch.where(_below(i * bq, k * bq, bq), Pm * CB, 0.0).sum(0)"),
 ("B3r dS keeps the diagonal (B22)", "torch.where(_below(i * bq, k * bq, bq), Pm * (Ci @ Bk.T), 0.0)", "(Pm * (Ci @ Bk.T))"),
 ("B3c dS keeps the diagonal (B22)", "torch.where(_below(i * bq, k * bq, bq), Pm * CB, 0.0)", "(Pm * CB)"),
 ("dS mask on block-local indices (B22)", "    t = torch.arange(bq) + i0\n    s = torch.arange(bq) + k0", "    t = torch.arange(bq)\n    s = torch.arange(bq)"),
 ("B3c chunk-state dxt dropped", "dx_ += w[:, None] * BgZ", "dx_ += 0 * BgZ"),
 ("B3c chunk-state dB dropped", "dB += w[:, None] * (xtk @ gz.T)", "dB += 0 * (xtk @ gz.T)"),
 ("q partial not stored (dT from Z lost)", "qp[pb, hh, c, j, k * bq:(k + 1) * bq] = q", "pass"),
 ("q not taken from dS", "dSc[pb, hh, c, j, k * bq:(k + 1) * bq] = dS - q", "dSc[pb, hh, c, j, k * bq:(k + 1) * bq] = dS"),
 ("column part of dS dropped", "dS = dSr.sum(3) + dSc.sum(3)", "dS = dSr.sum(3)"),
 ("state-pass dT not added", "dS[..., -1] += dT + qp.sum((3, 4))", "dS[..., -1] += qp.sum((3, 4))"),
 ("dC of p block 0 only", "dCp.sum((2, 3))[:, :l]", "dCp[:, :, :, 0].sum(2)[:, :l]"),
 ("dB partial overwritten across p blocks", "dBp[pb, rk, hh, j] = dB", "dBp[pb, rk, hh, 0] = dB"),
 ("p block of H_in ignored", "Hc, gz = Hin[pb, c, hh][:, pj], gZ[pb, c, hh][:, pj]", "Hc, gz = Hin[pb, c, hh][:, :pj.stop - pj.start], gZ[pb, c, hh][:, pj]"),
 ("F3 carried state without exp(S)", "acc + torch.exp(Si)[:, None] * (Ci @ Hin[pb, c, hh][:, pj])", "acc + (Ci @ Hin[pb, c, hh][:, pj])"),
]

if __name__ == "__main__":
    tmp = pathlib.Path(tempfile.mkdtemp())
    res = []
    for i, (name, old, new) in enumerate(BUGS):
        work = tmp / f"w{i}"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle", "data", "results"))
        f = work / "mamba" / "ssd_spec.py"
        src = f.read_text()
        if src.count(old) != 1:
            res.append((name, f"bad pattern ({src.count(old)} matches)"))
        else:
            f.write_text(src.replace(old, new))
            r = subprocess.run([PY, "-m", "pytest", "tests/test_ssd_spec.py", "-k", "tiled", "-x", "-q", "-p", "no:cacheprovider"], cwd=work, capture_output=True, text=True)
            res.append((name, "caught" if r.returncode else "SURVIVED"))
        shutil.rmtree(work, ignore_errors=True)
        print(f"{res[-1][1]:10s} {name}", flush=True)
    bad = [n for n, v in res if v != "caught"]
    print(f"\nplanted {len(BUGS)}, caught {len(BUGS) - len(bad)}, not caught {len(bad)}: {bad}")
