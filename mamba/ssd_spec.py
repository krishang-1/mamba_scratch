"""CPU specification of the SSD Triton kernels (mamba/ssd_triton.py): the same chunked steps, forward and a hand-written backward, as PyTorch
tensor code with no autograd. Any dtype; tested in fp64 against autograd through mamba/ssd.py (tests/test_ssd_spec.py). Derivation:
notes/SSD_KERNEL_PLAN.md section 3 (summarised here). Shapes as mamba/ssd_ref.py: x (b, l, h, p), dt (b, l, h), A (h,), B, C (b, l, n), D (h,).

Per chunk c of Q steps, S_t = within-chunk cumsum of dt A, T_c = S_{Q-1}, M_ts = exp(S_t - S_s) (s <= t), L = M o (C B^T):
  F1  Z_c      = B^T diag(exp(T_c - S)) xt                       (state chunk c leaves from its own inputs)
  F2  H_in,0   = H0,  H_in,c+1 = exp(T_c) H_in,c + Z_c           (state entering each chunk; H_in,nc is the final state)
  F3  y        = L xt + diag(exp(S)) C H_in,c + D x
Backward, G = dLoss/dy, gH = dLoss/d(final state):
  B1  R_c      = C^T diag(exp(S)) G                               (direct adjoint of H_in,c, through chunk c's own output)
  B2  Lam_nc   = gH,  Lam_c = R_c + exp(T_c) Lam_c+1,  gZ_c = Lam_c+1,  dT_c = exp(T_c) <H_in,c, Lam_c+1>,  dH0 = Lam_0
  B3  per chunk: dxt, per-head dB and dC, dS (the gradient on S), from the three terms of F3 and F1
then dU = reverse cumsum of dS inside each chunk (U = dt A), and dx, ddt, dA, dD, dB, dC as in finish().
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .ssd_ref import _segment_mask


def chunks(x, dt, A, B, C, chunk):
    """Pad l to a multiple of Q with dt = 0, x = 0 and reshape. Returns xc (b, c, Q, h, p), dtc (b, c, Q, h), Bc, Cc (b, c, Q, n), S (b, h, c, Q)."""
    b, l, h, p = x.shape
    q = min(chunk, l)
    pad = -l % q
    x, dt, B, C = F.pad(x, (0, 0, 0, 0, 0, pad)), F.pad(dt, (0, 0, 0, pad)), F.pad(B, (0, 0, 0, pad)), F.pad(C, (0, 0, 0, pad))
    nc = (l + pad) // q
    dtc = dt.reshape(b, nc, q, h)
    S = torch.cumsum(dtc * A, dim=2).permute(0, 3, 1, 2)
    return x.reshape(b, nc, q, h, p), dtc, B.reshape(b, nc, q, -1), C.reshape(b, nc, q, -1), S


def chunk_state(S, Bc, xt):
    """F1: Z (b, c, h, n, p)."""
    return torch.einsum("bhcs,bcsn,bcshp->bchnp", torch.exp(S[..., -1:] - S), Bc, xt)


def state_pass(Z, T, H0):
    """F2: H_in (b, c + 1, h, n, p); T (b, h, c) the chunk log decays."""
    H = [H0]
    for c in range(Z.shape[1]):
        H.append(torch.exp(T[:, :, c])[..., None, None] * H[-1] + Z[:, c])
    return torch.stack(H, 1)


def chunk_out(S, Bc, Cc, xt, xc, D, Hin):
    """F3: y (b, c, Q, h, p) from the intra-chunk term, the carried state H_in,c and the skip D x."""
    L = _segment_mask(S) * torch.einsum("bctn,bcsn->bcts", Cc, Bc)[:, None]
    y = torch.einsum("bhcts,bcshp->bcthp", L, xt)
    y = y + torch.einsum("bhct,bctn,bchnp->bcthp", torch.exp(S), Cc, Hin[:, :-1])
    return y + D[:, None] * xc


def forward(x, dt, A, B, C, D, h0=None, chunk=64):
    """y (b, l, h, p), final state (b, h, n, p), and what backward needs."""
    b, l, h, p = x.shape
    xc, dtc, Bc, Cc, S = chunks(x, dt, A, B, C, chunk)
    xt = dtc[..., None] * xc
    H0 = x.new_zeros(b, h, B.shape[-1], p) if h0 is None else h0
    Hin = state_pass(chunk_state(S, Bc, xt), S[..., -1], H0)
    y = chunk_out(S, Bc, Cc, xt, xc, D, Hin).reshape(b, -1, h, p)[:, :l]
    return y, Hin[:, -1], (xc, dtc, Bc, Cc, S, Hin)


def adjoint_pass(R, T, Hin, gH):
    """B2: Lam (b, c + 1, h, n, p) with Lam_c the total adjoint of H_in,c, and dT (b, h, c)."""
    nc = R.shape[1]
    Lam = [None] * (nc + 1)
    Lam[nc] = gH
    dT = []
    for c in reversed(range(nc)):
        e = torch.exp(T[:, :, c])[..., None, None]
        Lam[c] = R[:, c] + e * Lam[c + 1]
        dT.append((e * Hin[:, c] * Lam[c + 1]).sum((-1, -2)))
    return torch.stack(Lam, 1), torch.stack(dT[::-1], -1)


def chunk_bwd(S, Bc, Cc, xt, Gc, Hin, gZ):
    """B3: dxt (b, c, Q, h, p), per-head dB_h and dC_h (b, c, Q, h, n), dS (b, h, c, Q) without the dT term."""
    M = _segment_mask(S)
    CB = torch.einsum("bctn,bcsn->bcts", Cc, Bc)[:, None]
    eS, w = torch.exp(S), torch.exp(S[..., -1:] - S)
    Hc = Hin[:, :-1]
    # intra-chunk term y1 = L xt, L = M o (C B^T)
    dxt = torch.einsum("bhcts,bcthp->bcshp", M * CB, Gc)
    Pm = M * torch.einsum("bcthp,bcshp->bhcts", Gc, xt)
    dC = torch.einsum("bhcts,bcsn->bcthn", Pm, Bc)
    dB = torch.einsum("bhcts,bctn->bcshn", Pm, Cc)
    P = Pm * CB
    dS = P.sum(-1) - P.sum(-2)
    # carried-state term y2_t = exp(S_t) C_t^T H_in,c
    dC = dC + torch.einsum("bhct,bcthp,bchnp->bcthn", eS, Gc, Hc)
    dS = dS + eS * torch.einsum("bcthp,bctn,bchnp->bhct", Gc, Cc, Hc)
    # chunk state Z_c = B^T diag(w) xt with adjoint gZ_c
    dB = dB + torch.einsum("bhcs,bcshp,bchnp->bcshn", w, xt, gZ)
    dxt = dxt + torch.einsum("bhcs,bcsn,bchnp->bcshp", w, Bc, gZ)
    q = w * torch.einsum("bcsn,bchnp,bcshp->bhcs", Bc, gZ, xt)
    return dxt, dB, dC, dS - q, q.sum(-1)


def finish(dS, dxt, xc, dtc, Gc, A, D, l):
    """Reverse cumsum of dS inside each chunk (dU, U = dt A), then dx, ddt, dA, dD. dS (b, h, c, Q) already holds dT at its last step."""
    dU = torch.flip(torch.cumsum(torch.flip(dS, [-1]), -1), [-1]).permute(0, 2, 3, 1)          # (b, c, Q, h)
    dx = dtc[..., None] * dxt + D[:, None] * Gc
    ddt = A * dU + (xc * dxt).sum(-1)
    b, nc, q, h, p = xc.shape
    return (dx.reshape(b, -1, h, p)[:, :l], ddt.reshape(b, -1, h)[:, :l], (dtc * dU).sum((0, 1, 2)), (Gc * xc).sum((0, 1, 2, 4)))


def backward(gy, gH, x, dt, A, B, C, D, saved, chunk=64):
    """Gradients (dx, ddt, dA, dB, dC, dD, dh0) for gy (b, l, h, p) and gH (b, h, n, p) or None."""
    xc, dtc, Bc, Cc, S, Hin = saved
    b, l, h, p = x.shape
    q = xc.shape[2]
    Gc = F.pad(gy, (0, 0, 0, 0, 0, -l % q)).reshape(xc.shape)
    xt = dtc[..., None] * xc
    gH = torch.zeros_like(Hin[:, -1]) if gH is None else gH
    R = torch.einsum("bcqn,bhcq,bcqhp->bchnp", Cc, torch.exp(S), Gc)                           # B1
    Lam, dT = adjoint_pass(R, S[..., -1], Hin, gH)                                             # B2
    dxt, dB, dC, dS, dTq = chunk_bwd(S, Bc, Cc, xt, Gc, Hin, Lam[:, 1:])                       # B3
    dS = dS.clone()
    dS[..., -1] += dT + dTq                                                                    # T_c = S_{Q-1}
    dx, ddt, dA, dD = finish(dS, dxt, xc, dtc, Gc, A, D, l)
    dB = dB.sum(3).reshape(b, -1, B.shape[-1])[:, :l]
    dC = dC.sum(3).reshape(b, -1, C.shape[-1])[:, :l]
    return dx, ddt, dA, dB, dC, dD, Lam[:, 0]


# ---- the tiled kernels (B20): the same steps in blocks of bq time steps and bp columns of p, one function per Triton program ----------------
# Each function below computes what one program of mamba/ssd_triton.py computes, with the same loops and the same partial sums, so that the
# index algebra of the tiled kernels is checked on the CPU (tests/test_ssd_spec.py) before a GPU run. Q = chunk exactly (padding to nc Q), as
# in the kernels. Slow: loops in Python, for test sizes only.

def _tile_inputs(x, dt, A, B, C, chunk):
    b, l, h, p = x.shape
    nc = -(-l // chunk)
    pad = nc * chunk - l
    x, dt, B, C = F.pad(x, (0, 0, 0, 0, 0, pad)), F.pad(dt, (0, 0, 0, pad)), F.pad(B, (0, 0, 0, pad)), F.pad(C, (0, 0, 0, pad))
    S = (dt * A).reshape(b, nc, chunk, h).cumsum(2).permute(0, 3, 1, 2)                   # (b, h, nc, Q), as the kernel's S
    return x, dt, B, C, S, nc


def _decay(Si, Sk, i0, k0):
    """M[t, s] = exp(S_t - S_s) for chunk-local s <= t, else 0, between the row block starting at i0 and the column block starting at k0."""
    t = torch.arange(len(Si)) + i0
    s = torch.arange(len(Sk)) + k0
    return torch.exp(torch.where(t[:, None] >= s[None, :], Si[:, None] - Sk[None, :], torch.tensor(float("-inf"), dtype=Si.dtype)))


def _below(i0, k0, bq):
    """t > s strictly, between the row block at i0 and the column block at k0. The diagonal term exp(S_t - S_t) = 1 does not depend on S, so it
    is left out of dS: summed in as +v in B3r and -v in B3c, separately rounded, it left 1.2e-10 in dA where dA is exactly 0 (B22)."""
    t = torch.arange(bq) + i0
    s = torch.arange(bq) + k0
    return t[:, None] > s[None, :]


def tiled_forward(x, dt, A, B, C, D, h0=None, chunk=64, bq=32, bp=32):
    """F1 per (b h, c, p block), F2 as before, F3 per (b h, c, row block, p block). Returns y, final state, H_in (b, nc+1, h, n, p)."""
    b, l, h, p = x.shape
    n = B.shape[-1]
    bq = min(bq, chunk)
    x, dt, B, C, S, nc = _tile_inputs(x, dt, A, B, C, chunk)
    NI, NJ = chunk // bq, -(-p // bp)
    Z = x.new_zeros(b, nc, h, n, p)
    for pb in range(b):
        for hh in range(h):
            for c in range(nc):
                T = S[pb, hh, c, -1]
                for j in range(NJ):
                    pj = slice(j * bp, min((j + 1) * bp, p))
                    for i in range(NI):                                                  # F1: loop over row blocks
                        r = slice(c * chunk + i * bq, c * chunk + (i + 1) * bq)
                        Si = S[pb, hh, c, i * bq:(i + 1) * bq]
                        Z[pb, c, hh, :, pj] += B[pb, r].T @ ((torch.exp(T - Si) * dt[pb, r, hh])[:, None] * x[pb, r, hh, pj])
    H0 = x.new_zeros(b, h, n, p) if h0 is None else h0
    Hin = state_pass(Z, S[..., -1], H0)                                                  # F2
    y = torch.empty_like(x)
    for pb in range(b):
        for hh in range(h):
            for c in range(nc):
                for i in range(NI):
                    ri = slice(c * chunk + i * bq, c * chunk + (i + 1) * bq)
                    Si, Ci = S[pb, hh, c, i * bq:(i + 1) * bq], C[pb, ri]
                    for j in range(NJ):
                        pj = slice(j * bp, min((j + 1) * bp, p))
                        acc = x.new_zeros(bq, pj.stop - pj.start)
                        for k in range(i + 1):                                           # F3: s blocks up to and including the row block
                            rk = slice(c * chunk + k * bq, c * chunk + (k + 1) * bq)
                            Lm = _decay(Si, S[pb, hh, c, k * bq:(k + 1) * bq], i * bq, k * bq) * (Ci @ B[pb, rk].T)
                            acc += Lm @ (dt[pb, rk, hh][:, None] * x[pb, rk, hh, pj])
                        y[pb, ri, hh, pj] = acc + torch.exp(Si)[:, None] * (Ci @ Hin[pb, c, hh][:, pj]) + D[hh] * x[pb, ri, hh, pj]
    return y[:, :l], Hin[:, -1], Hin


def tiled_backward(gy, gH, x, dt, A, B, C, D, Hin, chunk=64, bq=32, bp=32):
    """B1 per (b h, c, p block); B2 as before; B3r per (b h, c, row block, p block): dC and the row part of dS; B3c per (b h, c, column block,
    p block): dxt, dB, the column part of dS and q. Per-p-block partials (dC, dB, dS, q) are summed afterwards, as the torch code after the
    kernels does. Returns (dx, ddt, dA, dB, dC, dD, dh0)."""
    b, l, h, p = x.shape
    n = B.shape[-1]
    bq = min(bq, chunk)
    x, dt, B, C, S, nc = _tile_inputs(x, dt, A, B, C, chunk)
    G = F.pad(gy, (0, 0, 0, 0, 0, nc * chunk - l))
    NI, NJ = chunk // bq, -(-p // bp)
    R = x.new_zeros(b, nc, h, n, p)
    for pb in range(b):
        for hh in range(h):
            for c in range(nc):
                for j in range(NJ):
                    pj = slice(j * bp, min((j + 1) * bp, p))
                    for i in range(NI):                                                  # B1
                        r = slice(c * chunk + i * bq, c * chunk + (i + 1) * bq)
                        R[pb, c, hh, :, pj] += (torch.exp(S[pb, hh, c, i * bq:(i + 1) * bq])[:, None] * C[pb, r]).T @ G[pb, r, hh, pj]
    gH = torch.zeros_like(Hin[:, -1]) if gH is None else gH
    Lam, dT = adjoint_pass(R, S[..., -1], Hin, gH)                                       # B2
    gZ = Lam[:, 1:]
    dxt = torch.zeros_like(x)
    dCp, dBp = x.new_zeros(b, nc * chunk, h, NJ, n), x.new_zeros(b, nc * chunk, h, NJ, n)
    dSr, dSc, qp = x.new_zeros(b, h, nc, NJ, chunk), x.new_zeros(b, h, nc, NJ, chunk), x.new_zeros(b, h, nc, NJ, chunk)
    for pb in range(b):
        for hh in range(h):
            for c in range(nc):
                Sc = S[pb, hh, c]
                for j in range(NJ):
                    pj = slice(j * bp, min((j + 1) * bp, p))
                    Hc, gz = Hin[pb, c, hh][:, pj], gZ[pb, c, hh][:, pj]
                    for i in range(NI):                                                  # B3r: rows t in block i
                        ri = slice(c * chunk + i * bq, c * chunk + (i + 1) * bq)
                        Si, Ci, Gi = Sc[i * bq:(i + 1) * bq], C[pb, ri], G[pb, ri, hh, pj]
                        dC, dS = x.new_zeros(bq, n), x.new_zeros(bq)
                        for k in range(i + 1):
                            rk = slice(c * chunk + k * bq, c * chunk + (k + 1) * bq)
                            Bk, xtk = B[pb, rk], dt[pb, rk, hh][:, None] * x[pb, rk, hh, pj]
                            M = _decay(Si, Sc[k * bq:(k + 1) * bq], i * bq, k * bq)
                            Pm = M * (Gi @ xtk.T)
                            dC += Pm @ Bk
                            dS += torch.where(_below(i * bq, k * bq, bq), Pm * (Ci @ Bk.T), 0.0).sum(1)
                        GH = Gi @ Hc.T
                        dC += torch.exp(Si)[:, None] * GH
                        dS += torch.exp(Si) * (GH * Ci).sum(1)
                        dCp[pb, ri, hh, j] = dC
                        dSr[pb, hh, c, j, i * bq:(i + 1) * bq] = dS
                    for k in range(NI):                                                  # B3c: columns s in block k
                        rk = slice(c * chunk + k * bq, c * chunk + (k + 1) * bq)
                        Sk, Bk = Sc[k * bq:(k + 1) * bq], B[pb, rk]
                        xtk = dt[pb, rk, hh][:, None] * x[pb, rk, hh, pj]
                        w = torch.exp(Sc[-1] - Sk)
                        dx_, dB, dS = x.new_zeros(bq, pj.stop - pj.start), x.new_zeros(bq, n), x.new_zeros(bq)
                        for i in range(k, NI):
                            ri = slice(c * chunk + i * bq, c * chunk + (i + 1) * bq)
                            Ci, Gi = C[pb, ri], G[pb, ri, hh, pj]
                            M = _decay(Sc[i * bq:(i + 1) * bq], Sk, i * bq, k * bq)
                            CB = Ci @ Bk.T
                            dx_ += (M * CB).T @ Gi
                            Pm = M * (Gi @ xtk.T)
                            dB += Pm.T @ Ci
                            dS -= torch.where(_below(i * bq, k * bq, bq), Pm * CB, 0.0).sum(0)
                        BgZ = Bk @ gz
                        dx_ += w[:, None] * BgZ
                        dB += w[:, None] * (xtk @ gz.T)
                        q = w * (BgZ * xtk).sum(1)
                        dxt[pb, rk, hh, pj] = dx_
                        dBp[pb, rk, hh, j] = dB
                        dSc[pb, hh, c, j, k * bq:(k + 1) * bq] = dS - q
                        qp[pb, hh, c, j, k * bq:(k + 1) * bq] = q
    dS = dSr.sum(3) + dSc.sum(3)                                                         # torch after the kernels
    dS[..., -1] += dT + qp.sum((3, 4))
    dU = dS.flip(-1).cumsum(-1).flip(-1).permute(0, 2, 3, 1).reshape(b, nc * chunk, h)
    dx = dt[..., None] * dxt + D[:, None] * G
    ddt = A * dU + (x * dxt).sum(-1)
    return (dx[:, :l], ddt[:, :l], (dt * dU).sum((0, 1)), dBp.sum((2, 3))[:, :l], dCp.sum((2, 3))[:, :l], (G * x).sum((0, 1, 3)), Lam[:, 0])
