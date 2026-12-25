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
MUTANTS = [                       # rewritten 2026-12-25 for the tiled kernels (B20); the same bug ideas as the 35 before, plus tiling bugs
 ("F1 weight exp(S) for exp(T - S)", "wxt = (tl.exp(T - Si) * _dtv(", "wxt = (tl.exp(Si) * _dtv("),
 ("F1 xt without dt", "wxt = (tl.exp(T - Si) * _dtv(dt_ptr, pb, h, r0, L, H, BQ))[:, None]", "wxt = (tl.exp(T - Si))[:, None]"),
 ("F1 only the first row block", "        for i0 in range(0, Q, BQ):\n            r0 = c * Q + i0\n            Si = tl.load(sbase + i0 + tl.arange(0, BQ))\n            wxt",
  "        for i0 in range(0, BQ, BQ):\n            r0 = c * Q + i0\n            Si = tl.load(sbase + i0 + tl.arange(0, BQ))\n            wxt"),
 ("F1 p block offset dropped in the store", "_np_store(Z_ptr, ((pb * NC + c) * H + h) * N * P, j * BW, Z,", "_np_store(Z_ptr, ((pb * NC + c) * H + h) * N * P, 0, Z,"),
 ("F2 state pass without decay", "st = tl.exp(T) * st + z", "st = st + z"),
 ("F2 h0 ignored", "st = tl.load(h0_ptr + bh * NP + offs, mask=m, other=0.0)", "st = tl.zeros([BLK], dtype=Z_ptr.dtype.element_ty)"),
 ("F2 H_in stored one chunk late", "tl.store(Hin_ptr + ((pb * (NC + 1) + c) * H + h) * NP + offs, st, mask=m)", "tl.store(Hin_ptr + ((pb * (NC + 1) + c + 1) * H + h) * NP + offs, st, mask=m)"),
 ("F2 final state not stored", "tl.store(Hin_ptr + ((pb * (NC + 1) + NC) * H + h) * NP + offs, st, mask=m)", "tl.store(Hin_ptr + ((pb * (NC + 1) + NC) * H + h) * NP + offs, st * 0.0, mask=m)"),
 ("mask keeps the upper triangle", "t[:, None] >= s[None, :], Si[:, None]", "t[:, None] <= s[None, :], Si[:, None]"),
 ("mask drops the diagonal", "t[:, None] >= s[None, :], Si[:, None]", "t[:, None] > s[None, :], Si[:, None]"),
 ("mask uses block-local indices", "t, s = i0 + tl.arange(0, BQ), k0 + tl.arange(0, BQ)\n        return tl.exp(", "t, s = tl.arange(0, BQ), tl.arange(0, BQ)\n        return tl.exp("),
 ("F3 diagonal block skipped", "        for k in range(0, i + 1):\n            rk = c * Q + k * BQ\n            Lm", "        for k in range(0, i):\n            rk = c * Q + k * BQ\n            Lm"),
 ("F3 D x dropped", " + tl.load(D_ptr + h) * _rows(x_ptr, pb, h, r0, j * BW, L, H, P, BQ, BW)\n", "\n"),
 ("F3 carried state without exp(S)", "y += tl.exp(Si)[:, None] * _mm(Ci, Hc, DOT)", "y += _mm(Ci, Hc, DOT)"),
 ("F3 reads H_in of the next chunk", "Hc = _np_tile(Hin_ptr, ((pb * (NC + 1) + c) * H + h) * N * P, j * BW, N, P, BN, BW)\n        y +=",
  "Hc = _np_tile(Hin_ptr, ((pb * (NC + 1) + c + 1) * H + h) * N * P, j * BW, N, P, BN, BW)\n        y +="),
 ("F3 y store without the time mask", "tl.store(y_ptr + ((pb * L + ts)[:, None] * H + h) * P + ps[None, :], y, mask=(ts < L)[:, None] & (ps < P)[None, :])",
  "tl.store(y_ptr + ((pb * L + ts)[:, None] * H + h) * P + ps[None, :], y, mask=(ps < P)[None, :])"),
 ("F3 row and p block swapped", "        i, j = ij // NJ, ij % NJ\n        sbase = S_ptr + (bh * NC + c) * Q\n        r0 = c * Q + i * BQ\n        Si = tl.load(sbase + i * BQ + tl.arange(0, BQ))\n        Ci = _bc(C_ptr, pb, r0, L, N, BQ, BN)\n        y =",
  "        i, j = ij % NJ, ij // NJ\n        sbase = S_ptr + (bh * NC + c) * Q\n        r0 = c * Q + i * BQ\n        Si = tl.load(sbase + i * BQ + tl.arange(0, BQ))\n        Ci = _bc(C_ptr, pb, r0, L, N, BQ, BN)\n        y ="),
 ("B1 R without exp(S)", "eC = tl.exp(tl.load(sbase + i0 + tl.arange(0, BQ)))[:, None] * _bc(C_ptr", "eC = _bc(C_ptr"),
 ("B2 gZ_c = Lam_c (stored after the update)",
  "            lam = tl.load(R_ptr + ((pb * NC + c) * H + h) * NP + offs, mask=m, other=0.0) + e * lam  # Lam_c\n",
  "            lam = tl.load(R_ptr + ((pb * NC + c) * H + h) * NP + offs, mask=m, other=0.0) + e * lam  # Lam_c\n"
  "            tl.store(gZ_ptr + ((pb * NC + c) * H + h) * NP + offs, lam, mask=m)\n"),
 ("B2 decays by the previous chunk's T", "e = tl.exp(tl.load(S_ptr + (bh * NC + c) * Q + Q - 1))", "e = tl.exp(tl.load(S_ptr + (bh * NC + c - 1) * Q + Q - 1))"),
 ("B2 dT pairs H_in,c+1", "hc = tl.load(Hin_ptr + ((pb * (NC + 1) + c) * H + h) * NP + offs, mask=m, other=0.0)", "hc = tl.load(Hin_ptr + ((pb * (NC + 1) + c + 1) * H + h) * NP + offs, mask=m, other=0.0)"),
 ("B2 gH ignored", "lam = tl.load(gH_ptr + bh * NP + offs, mask=m, other=0.0)", "lam = tl.zeros([BLK], dtype=gH_ptr.dtype.element_ty)"),
 ("B2 R ignored", "lam = tl.load(R_ptr + ((pb * NC + c) * H + h) * NP + offs, mask=m, other=0.0) + e * lam", "lam = e * lam"),
 ("B3r intra dC uses C", "dC += _mm(Pm, Bk, DOT)", "dC += _mm(Pm, Ci, DOT)"),
 ("B3r diagonal block skipped", "        for k in range(0, i + 1):\n            rk = c * Q + k * BQ\n            Bk", "        for k in range(0, i):\n            rk = c * Q + k * BQ\n            Bk"),
 ("B3r carried-state dC dropped", "dC += eS[:, None] * GH", "dC += 0.0 * GH"),
 ("B3r carried-state dS without exp(S)", "dS += eS * tl.sum(GH * Ci, axis=1)", "dS += tl.sum(GH * Ci, axis=1)"),
 ("B3r dC partial in p block 0 only", "tl.store(dCp_ptr + (((pb * L + ts)[:, None] * H + h) * NJ + j) * N", "tl.store(dCp_ptr + (((pb * L + ts)[:, None] * H + h) * NJ + 0) * N"),
 ("B3c intra dxt with M only", "dxt += _mm(tl.trans(M * CB), Gi, DOT)", "dxt += _mm(tl.trans(M), Gi, DOT)"),
 ("B3c intra dB uses B", "dB += _mm(tl.trans(Pm), Ci, DOT)", "dB += _mm(tl.trans(Pm), Bk, DOT)"),
 ("B3c dS column sums added", "dS -= tl.sum(tl.where(_below(i * BQ, k * BQ, BQ), Pm * CB, 0.0), axis=0)", "dS += tl.sum(tl.where(_below(i * BQ, k * BQ, BQ), Pm * CB, 0.0), axis=0)"),
 # B22 (2026-12-25): the diagonal left out of dS
 ("B3r dS keeps the diagonal (B22)", "tl.where(_below(i * BQ, k * BQ, BQ), Pm * _mm(Ci, tl.trans(Bk), DOT), 0.0)", "Pm * _mm(Ci, tl.trans(Bk), DOT)"),
 ("B3c dS keeps the diagonal (B22)", "tl.where(_below(i * BQ, k * BQ, BQ), Pm * CB, 0.0)", "Pm * CB"),
 ("dS mask uses block-local indices (B22)", "t, s = i0 + tl.arange(0, BQ), k0 + tl.arange(0, BQ)\n        return t[:, None] > s[None, :]", "t, s = tl.arange(0, BQ), tl.arange(0, BQ)\n        return t[:, None] > s[None, :]"),
 ("B3c row blocks from k + 1", "        for i in range(k, NI):", "        for i in range(k + 1, NI):"),
 ("B3c chunk-state dxt with exp(S) for w", "dxt += w[:, None] * BgZ", "dxt += tl.exp(Sk)[:, None] * BgZ"),
 ("B3c chunk-state dB dropped", "dB += w[:, None] * _mm(xtk, tl.trans(gZ), DOT)", "dB += 0.0 * _mm(xtk, tl.trans(gZ), DOT)"),
 ("B3c chunk-state dS sign", "tl.store(dSc_ptr + qs, dS - q)", "tl.store(dSc_ptr + qs, dS + q)"),
 ("B3c dB store without the time mask", "dB, mask=tm[:, None] & (ns < N)[None, :])", "dB, mask=(ns < N)[None, :])"),
 ("torch: state-pass dT not added", "dS[..., -1] += dTp.sum(1).reshape(b, h, nc) + qp.sum((3, 4))", "dS[..., -1] += qp.sum((3, 4))"),
 ("torch: chunk-state dT not added", "dS[..., -1] += dTp.sum(1).reshape(b, h, nc) + qp.sum((3, 4))", "dS[..., -1] += dTp.sum(1).reshape(b, h, nc)"),
 ("torch: column part of dS dropped", "dS = dSr.sum(3) + dSc.sum(3)", "dS = dSr.sum(3)"),
 ("torch: forward cumsum for reverse", "dU = dS.flip(-1).cumsum(-1).flip(-1)", "dU = dS.cumsum(-1)"),
 ("torch: ddt drops x . dxt", "ddt = A * dU + (x * dxt).sum(-1)", "ddt = A * dU"),
 ("torch: dB of head 0 only", "dBp.sum((2, 3)), dCp.sum((2, 3))", "dBp[:, :, 0].sum(2), dCp.sum((2, 3))"),
 ("torch: dC of p block 0 only", "dBp.sum((2, 3)), dCp.sum((2, 3))", "dBp.sum((2, 3)), dCp[:, :, :, 0].sum(2)"),
 ("torch: dA without dt", "(dt * dU).sum((0, 1))", "dU.sum((0, 1))"),
 ("B and C padding load 1", "mask=(ts < L)[:, None] & (ns < N)[None, :], other=0.0)\n\n    @triton.jit\n    def _dtv", "mask=(ts < L)[:, None] & (ns < N)[None, :], other=1.0)\n\n    @triton.jit\n    def _dtv"),
 ("tile wider than the chunk", "return min(TILE, Q), _width(n), BW", "return TILE, _width(n), BW"),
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
