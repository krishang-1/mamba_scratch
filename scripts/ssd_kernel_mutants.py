"""Bugs planted one at a time into mamba/ssd_triton.py, each in a scratch copy, then tests/test_ssd_kernel.py on the GPU (block 2 of 2026-12-24/25).

    python scripts/ssd_kernel_mutants.py OUT.json            (GPU; each mutant: pytest -x on the kernel test file)
    python scripts/ssd_kernel_mutants.py --check             (CPU: every old text occurs exactly once)
"""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
F = "mamba/ssd_triton.py"
MUTANTS = [
 ("F1 weight exp(S) for exp(T - S)", "wxt = (tl.exp(T - S) * dt)[:, None] * x", "wxt = (tl.exp(S) * dt)[:, None] * x"),
 ("F1 xt without dt", "wxt = (tl.exp(T - S) * dt)[:, None] * x", "wxt = (tl.exp(T - S))[:, None] * x"),
 ("F2 state pass without decay", "st = tl.exp(T) * st + z", "st = st + z"),
 ("F2 h0 ignored", "st = tl.load(h0_ptr + bh * NP + offs, mask=m, other=0.0)", "st = tl.zeros([BLK], dtype=Z_ptr.dtype.element_ty)"),
 ("F2 H_in stored one chunk late", "tl.store(Hin_ptr + ((pb * (NC + 1) + c) * H + h) * NP + offs, st, mask=m)", "tl.store(Hin_ptr + ((pb * (NC + 1) + c + 1) * H + h) * NP + offs, st, mask=m)"),
 ("F2 final state not stored", "tl.store(Hin_ptr + ((pb * (NC + 1) + NC) * H + h) * NP + offs, st, mask=m)", "tl.store(Hin_ptr + ((pb * (NC + 1) + NC) * H + h) * NP + offs, st * 0.0, mask=m)"),
 ("mask keeps the upper triangle", "qs[:, None] >= qs[None, :], diff", "qs[:, None] <= qs[None, :], diff"),
 ("mask drops the diagonal", "qs[:, None] >= qs[None, :], diff", "qs[:, None] > qs[None, :], diff"),
 ("F3 D x dropped", " + tl.load(D_ptr + h) * x\n", "\n"),
 ("F3 carried state without exp(S)", "tl.exp(S)[:, None] * _mm(Ct, Hc, DOT)", "_mm(Ct, Hc, DOT)"),
 ("F3 reads H_in of the next chunk", "# L = M o (C B^T)\n        Hc = _np_tile(Hin_ptr, ((pb * (NC + 1) + c) * H", "# L = M o (C B^T)\n        Hc = _np_tile(Hin_ptr, ((pb * (NC + 1) + c + 1) * H"),
 ("F3 y store without the time mask", "tl.store(y_ptr + ((pb * L + ts)[:, None] * H + h) * P + ps[None, :], y, mask=(ts < L)[:, None] & (ps < P)[None, :])",
  "tl.store(y_ptr + ((pb * L + ts)[:, None] * H + h) * P + ps[None, :], y, mask=(ps < P)[None, :])"),
 ("B1 R without exp(S)", "R = _mm(tl.trans(tl.exp(S)[:, None] * Ct), G, DOT)", "R = _mm(tl.trans(Ct), G, DOT)"),
 ("B2 gZ_c = Lam_c (stored after the update)",
  "            tl.store(gZ_ptr + ((pb * NC + c) * H + h) * NP + offs, lam, mask=m)                      # gZ_c = Lam_c+1\n            hc = tl.load(Hin_ptr + ((pb * (NC + 1) + c) * H + h) * NP + offs, mask=m, other=0.0)\n            tl.store(dTp_ptr + (bh * NBLK + blk) * NC + c, e * tl.sum(hc * lam, axis=0))             # this block's part of exp(T_c) <H_in,c, Lam_c+1>\n            lam = tl.load(R_ptr + ((pb * NC + c) * H + h) * NP + offs, mask=m, other=0.0) + e * lam  # Lam_c\n",
  "            hc = tl.load(Hin_ptr + ((pb * (NC + 1) + c) * H + h) * NP + offs, mask=m, other=0.0)\n            tl.store(dTp_ptr + (bh * NBLK + blk) * NC + c, e * tl.sum(hc * lam, axis=0))\n            lam = tl.load(R_ptr + ((pb * NC + c) * H + h) * NP + offs, mask=m, other=0.0) + e * lam\n            tl.store(gZ_ptr + ((pb * NC + c) * H + h) * NP + offs, lam, mask=m)\n"),
 ("B2 decays by the previous chunk's T", "e = tl.exp(tl.load(S_ptr + (bh * NC + c) * Q + Q - 1))", "e = tl.exp(tl.load(S_ptr + (bh * NC + tl.maximum(c - 1, 0)) * Q + Q - 1))"),
 ("B2 dT pairs H_in,c+1", "hc = tl.load(Hin_ptr + ((pb * (NC + 1) + c) * H + h) * NP + offs", "hc = tl.load(Hin_ptr + ((pb * (NC + 1) + c + 1) * H + h) * NP + offs"),
 ("B2 gH ignored", "lam = tl.load(gH_ptr + bh * NP + offs, mask=m, other=0.0)", "lam = tl.zeros([BLK], dtype=R_ptr.dtype.element_ty)"),
 ("B2 R ignored", "lam = tl.load(R_ptr + ((pb * NC + c) * H + h) * NP + offs, mask=m, other=0.0) + e * lam", "lam = e * lam"),
 ("B3 intra dxt with M only", "dxt = _mm(tl.trans(M * CB), G, DOT)", "dxt = _mm(tl.trans(M), G, DOT)"),
 ("B3 intra dC uses C", "dC = _mm(Pm, Bt, DOT)", "dC = _mm(Pm, Ct, DOT)"),
 ("B3 intra dB uses B", "dB = _mm(tl.trans(Pm), Ct, DOT)", "dB = _mm(tl.trans(Pm), Bt, DOT)"),
 ("B3 dS column sums added", "dS = tl.sum(Pf, axis=1) - tl.sum(Pf, axis=0)", "dS = tl.sum(Pf, axis=1) + tl.sum(Pf, axis=0)"),
 ("B3 carried-state dC dropped", "dC += eS[:, None] * GH", "dC += 0.0 * GH"),
 ("B3 carried-state dS without exp(S)", "dS += eS * tl.sum(GH * Ct, axis=1)", "dS += tl.sum(GH * Ct, axis=1)"),
 ("B3 chunk-state dxt with exp(S) for w", "dxt += w[:, None] * BgZ", "dxt += eS[:, None] * BgZ"),
 ("B3 chunk-state dB dropped", "dB += w[:, None] * _mm(xt, tl.trans(gZ), DOT)", "dB += 0.0 * w[:, None] * _mm(xt, tl.trans(gZ), DOT)"),
 ("B3 chunk-state dS sign", "dS = dS - q + tl.where(", "dS = dS + q + tl.where("),
 ("B3 chunk-state dT dropped", "dS = dS - q + tl.where(qs == Q - 1, tl.sum(q, axis=0), 0.0)", "dS = dS - q"),
 ("B3 dB store without the time mask", "nm = tm[:, None] & (ns < N)[None, :]", "nm = (ns < N)[None, :] & (qs >= 0)[:, None]"),
 ("torch: state-pass dT not added", "dS[..., -1] += dTp.sum(1).reshape(b, h, nc)", "dS[..., -1] += 0.0"),
 ("torch: forward cumsum for reverse", "dU = dS.flip(-1).cumsum(-1).flip(-1)", "dU = dS.cumsum(-1)"),
 ("torch: ddt drops x . dxt", "ddt = A * dU + (x * dxt).sum(-1)", "ddt = A * dU"),
 ("torch: dB of head 0 only", "dB_h.sum(2), dC_h.sum(2)", "dB_h[:, :, 0], dC_h.sum(2)"),
 ("torch: dA without dt", "(dt * dU).sum((0, 1))", "dU.sum((0, 1))"),
 ("B padding loads 1", "Bt = tl.load(B_ptr + row[:, None] * N + ns[None, :], mask=bm, other=0.0)", "Bt = tl.load(B_ptr + row[:, None] * N + ns[None, :], mask=bm, other=1.0)"),
]


def check():
    src = (ROOT / F).read_text()
    bad = [(n, src.count(o)) for n, o, _ in MUTANTS if src.count(o) != 1]
    print(f"{len(MUTANTS)} mutants; patterns not matching exactly once: {bad}")
    return not bad


def main(out):
    res = {"file": F, "tests": "tests/test_ssd_kernel.py -x", "mutants": []}
    tmp = pathlib.Path(tempfile.mkdtemp())
    for name, old, new in MUTANTS:
        work = tmp / "w"
        if work.exists():
            shutil.rmtree(work)
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle", "data", "results"))
        p = work / F
        p.write_text(p.read_text().replace(old, new))
        t = time.time()
        r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_ssd_kernel.py", "-x", "-q", "-p", "no:cacheprovider"], cwd=work, capture_output=True,
                           text=True, timeout=1800)
        lines = (r.stdout + r.stderr).strip().splitlines()
        res["mutants"].append({"name": name, "caught": r.returncode != 0, "seconds": round(time.time() - t, 1), "summary": lines[-1] if lines else ""})
        print(("caught   " if r.returncode else "SURVIVED ") + name, res["mutants"][-1]["seconds"], flush=True)
        pathlib.Path(out).write_text(json.dumps(res, indent=1))
    caught = sum(m["caught"] for m in res["mutants"])
    res["caught"], res["total"] = caught, len(MUTANTS)
    pathlib.Path(out).write_text(json.dumps(res, indent=1))
    print(f"caught {caught} of {len(MUTANTS)}", flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "--check":
        sys.exit(0 if check() else 1)
    main(sys.argv[1])
