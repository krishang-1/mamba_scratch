"""Mamba-2 SSD in Triton, forward and backward: the chunked algorithm of mamba/ssd_spec.py (its CPU specification, tested in fp64 against autograd),
mapped onto a GPU. Optional and separate from everything in v1.1: reached only through SSD_SCANS["kernel"] in mamba/ssd.py; no model uses it.
Needs CUDA and Triton; elsewhere it raises a clear RuntimeError. Design, derivation and memory: notes/SSD_KERNEL_PLAN.md. No speed claims.

Kernels. Q (chunk) a power of two >= 16; n padded to a power of two >= 16, at most 128. Every chunk kernel works on tiles of at most 32 time steps
and 32 columns of p (BQ, BW; bug B20: whole-chunk tiles needed more shared memory than the T4's 64 KB); the CPU mirror of each program is
mamba/ssd_spec.py tiled_forward / tiled_backward.
  F1  _chunk_state_fwd   (b h, c, p block)            Z_c = B^T diag(exp(T_c - S)) xt, summed over row blocks       (b, nc, h, n, p)
  F2  _state_pass_fwd    (b h, block of n p)          H_in,c+1 = exp(T_c) H_in,c + Z_c, loop over chunks
  F3  _chunk_out_fwd     (b h, c, row block x p block) y = sum_{k <= i} (M o C_i B_k^T) xt_k + diag(exp(S_i)) C_i H_in,c + D x
  B1  _chunk_dH_bwd      (b h, c, p block)            R_c = C^T diag(exp(S)) G, summed over row blocks
  B2  _state_pass_bwd    (b h, block of n p)          Lam_c = R_c + exp(T_c) Lam_c+1, gZ_c = Lam_c+1, dT_c = exp(T_c) <H_in,c, Lam_c+1>
  B3r _chunk_bwd_rows    (b h, c, row block x p block) this p block's part of dC and of the row sums in dS
  B3c _chunk_bwd_cols    (b h, c, column block x p block) dxt; this p block's part of dB, of the column sums in dS, and of q (dT_c from Z_c)
The within-chunk cumsum S, its reverse cumsum in backward, and the reductions to dx, ddt, dA, dD, dB, dC are small O(b l h) torch ops.
B and C are shared by the heads, and dB, dC, dS sum over p: they are written as per-head and per-p-block partials and summed in torch, so there
are no atomics and two runs are bit-identical.
fp32 or fp64 inputs, computed in that precision. fp32 products use tl.dot with input_precision="ieee" (the T4 has no TF32 anyway). fp64 products use
a broadcast-multiply-sum (_mm with DOT=False), for the fp64 tests at small shapes only: everything else in the kernels is the same code.
"""
from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import Tensor
from torch.autograd.function import once_differentiable

try:
    import triton
    import triton.language as tl
    HAVE_TRITON = True
except ImportError:  # laptop without Triton
    HAVE_TRITON = False

DEFAULT_CHUNK = 64
MAX_WIDTH = 128


if HAVE_TRITON:
    @triton.jit
    def _mm(a, b, DOT: tl.constexpr):
        if DOT:
            return tl.dot(a, b, input_precision="ieee")
        else:
            return tl.sum(a[:, :, None] * b[None, :, :], axis=1)

    @triton.jit
    def _rows(ptr, pb, h, r0, j0, L, H, P, BQ: tl.constexpr, BW: tl.constexpr):
        """Rows r0 .. r0+BQ, columns j0 .. j0+BW of a (b, l, h, P) tensor; steps past l and columns past P load as 0."""
        ts, ps = r0 + tl.arange(0, BQ), j0 + tl.arange(0, BW)
        return tl.load(ptr + ((pb * L + ts)[:, None] * H + h) * P + ps[None, :], mask=(ts < L)[:, None] & (ps < P)[None, :], other=0.0)

    @triton.jit
    def _bc(ptr, pb, r0, L, N, BQ: tl.constexpr, BN: tl.constexpr):
        """Rows r0 .. r0+BQ of B or C (b, l, n), padded to BN columns."""
        ts, ns = r0 + tl.arange(0, BQ), tl.arange(0, BN)
        return tl.load(ptr + (pb * L + ts)[:, None] * N + ns[None, :], mask=(ts < L)[:, None] & (ns < N)[None, :], other=0.0)

    @triton.jit
    def _dtv(dt_ptr, pb, h, r0, L, H, BQ: tl.constexpr):
        ts = r0 + tl.arange(0, BQ)
        return tl.load(dt_ptr + (pb * L + ts) * H + h, mask=ts < L, other=0.0)

    @triton.jit
    def _decay(Si, Sk, i0, k0, BQ: tl.constexpr):
        """M[t, s] = exp(S_t - S_s) for chunk-local s <= t, else 0, between the row block at i0 and the column block at k0; the difference is
        masked to -inf above the diagonal before exp, so exp never overflows."""
        t, s = i0 + tl.arange(0, BQ), k0 + tl.arange(0, BQ)
        return tl.exp(tl.where(t[:, None] >= s[None, :], Si[:, None] - Sk[None, :], float("-inf")))

    @triton.jit
    def _below(i0, k0, BQ: tl.constexpr):
        """t > s strictly, between the row block at i0 and the column block at k0. The diagonal term exp(S_t - S_t) = 1 does not depend on S,
        so it is left out of dS (B22: as +v in B3r and -v in B3c, rounded apart, it left 1.2e-10 in dA where dA is exactly 0)."""
        t, s = i0 + tl.arange(0, BQ), k0 + tl.arange(0, BQ)
        return t[:, None] > s[None, :]

    @triton.jit
    def _np_tile(ptr, base, j0, N, P, BN: tl.constexpr, BW: tl.constexpr):
        """Columns j0 .. j0+BW of an (n, p) state slice at ptr + base, padded with zeros."""
        ns, ps = tl.arange(0, BN), j0 + tl.arange(0, BW)
        return tl.load(ptr + base + ns[:, None] * P + ps[None, :], mask=(ns < N)[:, None] & (ps < P)[None, :], other=0.0)

    @triton.jit
    def _np_store(ptr, base, j0, v, N, P, BN: tl.constexpr, BW: tl.constexpr):
        ns, ps = tl.arange(0, BN), j0 + tl.arange(0, BW)
        tl.store(ptr + base + ns[:, None] * P + ps[None, :], v, mask=(ns < N)[:, None] & (ps < P)[None, :])

    @triton.jit
    def _chunk_state_fwd(x_ptr, dt_ptr, B_ptr, S_ptr, Z_ptr, L, H, N, P, NC,
                         Q: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr, BW: tl.constexpr, DOT: tl.constexpr):
        """F1, program (b h, c, p block): Z_c[:, block] = sum over row blocks of B^T diag(exp(T_c - S)) xt."""
        bh, c, j = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        pb, h = bh // H, bh % H
        sbase = S_ptr + (bh * NC + c) * Q
        T = tl.load(sbase + Q - 1)
        Z = tl.zeros([BN, BW], dtype=x_ptr.dtype.element_ty)
        for i0 in range(0, Q, BQ):
            r0 = c * Q + i0
            Si = tl.load(sbase + i0 + tl.arange(0, BQ))
            wxt = (tl.exp(T - Si) * _dtv(dt_ptr, pb, h, r0, L, H, BQ))[:, None] * _rows(x_ptr, pb, h, r0, j * BW, L, H, P, BQ, BW)
            Z += _mm(tl.trans(_bc(B_ptr, pb, r0, L, N, BQ, BN)), wxt, DOT)
        _np_store(Z_ptr, ((pb * NC + c) * H + h) * N * P, j * BW, Z, N, P, BN, BW)

    @triton.jit
    def _state_pass_fwd(Z_ptr, S_ptr, h0_ptr, Hin_ptr, H, NP, NC, Q: tl.constexpr, HAS_H0: tl.constexpr, BLK: tl.constexpr):
        bh, blk = tl.program_id(0), tl.program_id(1)
        pb, h = bh // H, bh % H
        offs = blk * BLK + tl.arange(0, BLK)
        m = offs < NP
        if HAS_H0:
            st = tl.load(h0_ptr + bh * NP + offs, mask=m, other=0.0)
        else:
            st = tl.zeros([BLK], dtype=Z_ptr.dtype.element_ty)
        for c in range(NC):
            tl.store(Hin_ptr + ((pb * (NC + 1) + c) * H + h) * NP + offs, st, mask=m)
            T = tl.load(S_ptr + (bh * NC + c) * Q + Q - 1)
            z = tl.load(Z_ptr + ((pb * NC + c) * H + h) * NP + offs, mask=m, other=0.0)
            st = tl.exp(T) * st + z
        tl.store(Hin_ptr + ((pb * (NC + 1) + NC) * H + h) * NP + offs, st, mask=m)

    @triton.jit
    def _chunk_out_fwd(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, D_ptr, Hin_ptr, y_ptr, L, H, N, P, NC,
                       Q: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr, BW: tl.constexpr, NJ: tl.constexpr, DOT: tl.constexpr):
        """F3, program (b h, c, row block i x p block j): y[i, j] = sum_{k <= i} (M o C_i B_k^T) xt[k, j] + diag(exp(S_i)) C_i H_in,c[:, j] + D x[i, j]."""
        bh, c, ij = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        pb, h = bh // H, bh % H
        i, j = ij // NJ, ij % NJ
        sbase = S_ptr + (bh * NC + c) * Q
        r0 = c * Q + i * BQ
        Si = tl.load(sbase + i * BQ + tl.arange(0, BQ))
        Ci = _bc(C_ptr, pb, r0, L, N, BQ, BN)
        y = tl.zeros([BQ, BW], dtype=x_ptr.dtype.element_ty)
        for k in range(0, i + 1):
            rk = c * Q + k * BQ
            Lm = _decay(Si, tl.load(sbase + k * BQ + tl.arange(0, BQ)), i * BQ, k * BQ, BQ) * _mm(Ci, tl.trans(_bc(B_ptr, pb, rk, L, N, BQ, BN)), DOT)
            y += _mm(Lm, _dtv(dt_ptr, pb, h, rk, L, H, BQ)[:, None] * _rows(x_ptr, pb, h, rk, j * BW, L, H, P, BQ, BW), DOT)
        Hc = _np_tile(Hin_ptr, ((pb * (NC + 1) + c) * H + h) * N * P, j * BW, N, P, BN, BW)
        y += tl.exp(Si)[:, None] * _mm(Ci, Hc, DOT) + tl.load(D_ptr + h) * _rows(x_ptr, pb, h, r0, j * BW, L, H, P, BQ, BW)
        ts, ps = r0 + tl.arange(0, BQ), j * BW + tl.arange(0, BW)
        tl.store(y_ptr + ((pb * L + ts)[:, None] * H + h) * P + ps[None, :], y, mask=(ts < L)[:, None] & (ps < P)[None, :])

    @triton.jit
    def _chunk_dH_bwd(C_ptr, S_ptr, gy_ptr, R_ptr, L, H, N, P, NC,
                      Q: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr, BW: tl.constexpr, DOT: tl.constexpr):
        """B1, program (b h, c, p block): R_c[:, j] = sum over row blocks of C^T diag(exp(S)) G[:, j]."""
        bh, c, j = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        pb, h = bh // H, bh % H
        sbase = S_ptr + (bh * NC + c) * Q
        R = tl.zeros([BN, BW], dtype=gy_ptr.dtype.element_ty)
        for i0 in range(0, Q, BQ):
            r0 = c * Q + i0
            eC = tl.exp(tl.load(sbase + i0 + tl.arange(0, BQ)))[:, None] * _bc(C_ptr, pb, r0, L, N, BQ, BN)
            R += _mm(tl.trans(eC), _rows(gy_ptr, pb, h, r0, j * BW, L, H, P, BQ, BW), DOT)
        _np_store(R_ptr, ((pb * NC + c) * H + h) * N * P, j * BW, R, N, P, BN, BW)

    @triton.jit
    def _state_pass_bwd(R_ptr, S_ptr, Hin_ptr, gH_ptr, gZ_ptr, dTp_ptr, dh0_ptr, H, NP, NC, NBLK, Q: tl.constexpr, BLK: tl.constexpr):
        bh, blk = tl.program_id(0), tl.program_id(1)
        pb, h = bh // H, bh % H
        offs = blk * BLK + tl.arange(0, BLK)
        m = offs < NP
        lam = tl.load(gH_ptr + bh * NP + offs, mask=m, other=0.0)            # Lam_nc = gradient on the final state
        for ci in range(NC):
            c = NC - 1 - ci
            e = tl.exp(tl.load(S_ptr + (bh * NC + c) * Q + Q - 1))            # exp(T_c): chunk c's own decay, also on the way back
            tl.store(gZ_ptr + ((pb * NC + c) * H + h) * NP + offs, lam, mask=m)                      # gZ_c = Lam_c+1
            hc = tl.load(Hin_ptr + ((pb * (NC + 1) + c) * H + h) * NP + offs, mask=m, other=0.0)
            tl.store(dTp_ptr + (bh * NBLK + blk) * NC + c, e * tl.sum(hc * lam, axis=0))             # this block's part of exp(T_c) <H_in,c, Lam_c+1>
            lam = tl.load(R_ptr + ((pb * NC + c) * H + h) * NP + offs, mask=m, other=0.0) + e * lam  # Lam_c
        tl.store(dh0_ptr + bh * NP + offs, lam, mask=m)

    @triton.jit
    def _chunk_bwd_rows(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, gy_ptr, Hin_ptr, dCp_ptr, dSr_ptr, L, H, N, P, NC,
                        Q: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr, BW: tl.constexpr, NJ: tl.constexpr, DOT: tl.constexpr):
        """B3r, program (b h, c, row block i x p block j): this p block's part of dC (rows i) and of the row part of dS:
        intra-chunk Pm = M o (G_i xt_k^T) over k <= i, then the carried-state term exp(S_t) C_t^T H_in,c."""
        bh, c, ij = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        pb, h = bh // H, bh % H
        i, j = ij // NJ, ij % NJ
        sbase = S_ptr + (bh * NC + c) * Q
        r0 = c * Q + i * BQ
        Si = tl.load(sbase + i * BQ + tl.arange(0, BQ))
        Ci = _bc(C_ptr, pb, r0, L, N, BQ, BN)
        Gi = _rows(gy_ptr, pb, h, r0, j * BW, L, H, P, BQ, BW)
        dC = tl.zeros([BQ, BN], dtype=x_ptr.dtype.element_ty)
        dS = tl.zeros([BQ], dtype=x_ptr.dtype.element_ty)
        for k in range(0, i + 1):
            rk = c * Q + k * BQ
            Bk = _bc(B_ptr, pb, rk, L, N, BQ, BN)
            xtk = _dtv(dt_ptr, pb, h, rk, L, H, BQ)[:, None] * _rows(x_ptr, pb, h, rk, j * BW, L, H, P, BQ, BW)
            Pm = _decay(Si, tl.load(sbase + k * BQ + tl.arange(0, BQ)), i * BQ, k * BQ, BQ) * _mm(Gi, tl.trans(xtk), DOT)
            dC += _mm(Pm, Bk, DOT)
            dS += tl.sum(tl.where(_below(i * BQ, k * BQ, BQ), Pm * _mm(Ci, tl.trans(Bk), DOT), 0.0), axis=1)
        GH = _mm(Gi, tl.trans(_np_tile(Hin_ptr, ((pb * (NC + 1) + c) * H + h) * N * P, j * BW, N, P, BN, BW)), DOT)     # (BQ, BN)
        eS = tl.exp(Si)
        dC += eS[:, None] * GH
        dS += eS * tl.sum(GH * Ci, axis=1)
        ts, ns = r0 + tl.arange(0, BQ), tl.arange(0, BN)
        tl.store(dCp_ptr + (((pb * L + ts)[:, None] * H + h) * NJ + j) * N + ns[None, :], dC, mask=(ts < L)[:, None] & (ns < N)[None, :])
        tl.store(dSr_ptr + ((bh * NC + c) * NJ + j) * Q + i * BQ + tl.arange(0, BQ), dS)

    @triton.jit
    def _chunk_bwd_cols(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, gy_ptr, gZ_ptr, dxt_ptr, dBp_ptr, dSc_ptr, qp_ptr, L, H, N, P, NC,
                        Q: tl.constexpr, BQ: tl.constexpr, BN: tl.constexpr, BW: tl.constexpr, NJ: tl.constexpr, NI: tl.constexpr, DOT: tl.constexpr):
        """B3c, program (b h, c, column block k x p block j): dxt (rows k, columns j; exact), this p block's part of dB (rows k), of the column part
        of dS, and of q_s = w_s B_s^T gZ xt_s (the chunk-state term; its sum is dT_c from Z_c)."""
        bh, c, kj = tl.program_id(0), tl.program_id(1), tl.program_id(2)
        pb, h = bh // H, bh % H
        k, j = kj // NJ, kj % NJ
        sbase = S_ptr + (bh * NC + c) * Q
        rk = c * Q + k * BQ
        Sk = tl.load(sbase + k * BQ + tl.arange(0, BQ))
        Bk = _bc(B_ptr, pb, rk, L, N, BQ, BN)
        xtk = _dtv(dt_ptr, pb, h, rk, L, H, BQ)[:, None] * _rows(x_ptr, pb, h, rk, j * BW, L, H, P, BQ, BW)
        dxt = tl.zeros([BQ, BW], dtype=x_ptr.dtype.element_ty)
        dB = tl.zeros([BQ, BN], dtype=x_ptr.dtype.element_ty)
        dS = tl.zeros([BQ], dtype=x_ptr.dtype.element_ty)
        for i in range(k, NI):
            r0 = c * Q + i * BQ
            Ci = _bc(C_ptr, pb, r0, L, N, BQ, BN)
            Gi = _rows(gy_ptr, pb, h, r0, j * BW, L, H, P, BQ, BW)
            M = _decay(tl.load(sbase + i * BQ + tl.arange(0, BQ)), Sk, i * BQ, k * BQ, BQ)
            CB = _mm(Ci, tl.trans(Bk), DOT)
            dxt += _mm(tl.trans(M * CB), Gi, DOT)
            Pm = M * _mm(Gi, tl.trans(xtk), DOT)
            dB += _mm(tl.trans(Pm), Ci, DOT)
            dS -= tl.sum(tl.where(_below(i * BQ, k * BQ, BQ), Pm * CB, 0.0), axis=0)
        gZ = _np_tile(gZ_ptr, ((pb * NC + c) * H + h) * N * P, j * BW, N, P, BN, BW)
        w = tl.exp(tl.load(sbase + Q - 1) - Sk)
        BgZ = _mm(Bk, gZ, DOT)                                               # (BQ, BW)
        dxt += w[:, None] * BgZ
        dB += w[:, None] * _mm(xtk, tl.trans(gZ), DOT)
        q = w * tl.sum(BgZ * xtk, axis=1)
        ts, ps, ns = rk + tl.arange(0, BQ), j * BW + tl.arange(0, BW), tl.arange(0, BN)
        tm = ts < L
        tl.store(dxt_ptr + ((pb * L + ts)[:, None] * H + h) * P + ps[None, :], dxt, mask=tm[:, None] & (ps < P)[None, :])
        tl.store(dBp_ptr + (((pb * L + ts)[:, None] * H + h) * NJ + j) * N + ns[None, :], dB, mask=tm[:, None] & (ns < N)[None, :])
        qs = ((bh * NC + c) * NJ + j) * Q + k * BQ + tl.arange(0, BQ)
        tl.store(dSc_ptr + qs, dS - q)
        tl.store(qp_ptr + qs, q)


def _width(k: int) -> int:
    return max(16, 1 << (k - 1).bit_length())


TILE = 32       # rows of a chunk and columns of p per program (B20: whole-chunk tiles needed up to 113 KB of shared memory; the T4 has 64 KB)
WARPS = 4       # per program, every SSD kernel


def _settings() -> tuple[int, int, int]:
    """(row tile cap, p tile cap, warps): (TILE, TILE, WARPS), or MAMBA_SSD_TILE_Q, MAMBA_SSD_TILE_P and MAMBA_SSD_WARPS if all three are set
    (the tile sweep; read at every call, as MAMBA_KERNEL_BD is for the Mamba-1 kernel). Powers of two; the row tile must divide the chunk."""
    if "MAMBA_SSD_TILE_Q" in os.environ:
        return int(os.environ["MAMBA_SSD_TILE_Q"]), int(os.environ["MAMBA_SSD_TILE_P"]), int(os.environ["MAMBA_SSD_WARPS"])
    return TILE, TILE, WARPS


def _tiles(Q: int, n: int, p: int, dtype) -> tuple[int, int, int, int, bool, int]:
    """BQ (time steps per block, divides Q), BN (padded n), BW (p columns per block), NJ (p blocks), DOT (tl.dot for fp32), W (warps)."""
    TQ, TP, W = _settings()
    BW = min(TP, _width(p))
    return min(TQ, Q), _width(n), BW, -(-p // BW), dtype == torch.float32, W


def _check(x: Tensor, chunk: int, n: int, p: int):
    if not HAVE_TRITON:
        raise RuntimeError('SSD scan "kernel" needs the triton package, which is not installed here')
    if not x.is_cuda:
        raise RuntimeError('SSD scan "kernel" needs a CUDA tensor; use SSD_SCANS["torch"] on CPU')
    if x.dtype not in (torch.float32, torch.float64):
        raise ValueError(f'SSD scan "kernel" supports fp32 and fp64 inputs, got {x.dtype}')
    if chunk < 16 or chunk & (chunk - 1):
        raise ValueError(f"chunk must be a power of two >= 16, got {chunk}")
    if n > MAX_WIDTH or p > MAX_WIDTH:
        raise ValueError(f"state size n and head width p must be <= {MAX_WIDTH}, got n={n}, p={p}")


class _SSDKernel(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dt, A, B, C, D, h0, chunk):
        b, l, h, p = x.shape
        n = B.shape[-1]
        _check(x, chunk, n, p)
        if min(b, l, h, p, n) < 1:
            raise ValueError("SSD scan \"kernel\" needs b, l, h, p, n >= 1")
        dtype = x.dtype
        x, dt, B, C = (t.to(dtype).contiguous() for t in (x, dt, B, C))
        A, D = A.to(dtype).contiguous(), D.to(dtype).contiguous()
        Q, nc = chunk, -(-l // chunk)
        if b * nc * Q * h * max(p, n, 1) >= 2**31 or b * (nc + 1) * h * n * p >= 2**31:
            raise ValueError('SSD scan "kernel" uses int32 offsets: the inputs or the chunk states are too large')
        S = (F.pad(dt, (0, 0, 0, nc * Q - l)) * A).reshape(b, nc, Q, h).cumsum(2).permute(0, 3, 1, 2).contiguous()    # (b, h, nc, Q)
        BQ, BN, BW, NJ, DOT, W = _tiles(Q, n, p, dtype)
        BLK = min(1024, _width(n * p))
        with torch.cuda.device(x.device):
            Z = torch.empty(b, nc, h, n, p, device=x.device, dtype=dtype)
            _chunk_state_fwd[(b * h, nc, NJ)](x, dt, B, S, Z, l, h, n, p, nc, Q=Q, BQ=BQ, BN=BN, BW=BW, DOT=DOT, num_warps=W)
            Hin = torch.empty(b, nc + 1, h, n, p, device=x.device, dtype=dtype)
            h0c = None if h0 is None else h0.to(dtype).contiguous()
            _state_pass_fwd[(b * h, triton.cdiv(n * p, BLK))](Z, S, h0c if h0c is not None else Z, Hin, h, n * p, nc, Q=Q, HAS_H0=h0 is not None, BLK=BLK)
            y = torch.empty_like(x)
            _chunk_out_fwd[(b * h, nc, (Q // BQ) * NJ)](x, dt, B, C, S, D, Hin, y, l, h, n, p, nc, Q=Q, BQ=BQ, BN=BN, BW=BW, NJ=NJ, DOT=DOT, num_warps=W)
        ctx.save_for_backward(x, dt, A, B, C, D, S, Hin)
        ctx.cfg = (chunk, h0 is not None)
        return y, Hin[:, -1].clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, gy, gH):
        x, dt, A, B, C, D, S, Hin = ctx.saved_tensors
        Q, has_h0 = ctx.cfg
        b, l, h, p = x.shape
        n, nc, dtype = B.shape[-1], S.shape[2], x.dtype
        BQ, BN, BW, NJ, DOT, W = _tiles(Q, n, p, dtype)
        NI = Q // BQ
        BLK = min(1024, _width(n * p))
        NBLK = triton.cdiv(n * p, BLK)
        gy = torch.zeros_like(x) if gy is None else gy.to(dtype).contiguous()
        gH = torch.zeros(b, h, n, p, device=x.device, dtype=dtype) if gH is None else gH.to(dtype).contiguous()
        f = dict(device=x.device, dtype=dtype)
        with torch.cuda.device(x.device):
            R = torch.empty(b, nc, h, n, p, **f)
            _chunk_dH_bwd[(b * h, nc, NJ)](C, S, gy, R, l, h, n, p, nc, Q=Q, BQ=BQ, BN=BN, BW=BW, DOT=DOT, num_warps=W)
            gZ, dTp, dh0 = torch.empty(b, nc, h, n, p, **f), torch.empty(b * h, NBLK, nc, **f), torch.empty(b, h, n, p, **f)
            _state_pass_bwd[(b * h, NBLK)](R, S, Hin, gH, gZ, dTp, dh0, h, n * p, nc, NBLK, Q=Q, BLK=BLK)
            dCp, dSr = torch.empty(b, l, h, NJ, n, **f), torch.empty(b, h, nc, NJ, Q, **f)
            _chunk_bwd_rows[(b * h, nc, NI * NJ)](x, dt, B, C, S, gy, Hin, dCp, dSr, l, h, n, p, nc, Q=Q, BQ=BQ, BN=BN, BW=BW, NJ=NJ, DOT=DOT, num_warps=W)
            dxt, dBp, dSc, qp = torch.empty(b, l, h, p, **f), torch.empty(b, l, h, NJ, n, **f), torch.empty(b, h, nc, NJ, Q, **f), torch.empty(b, h, nc, NJ, Q, **f)
            _chunk_bwd_cols[(b * h, nc, NI * NJ)](x, dt, B, C, S, gy, gZ, dxt, dBp, dSc, qp, l, h, n, p, nc, Q=Q, BQ=BQ, BN=BN, BW=BW, NJ=NJ, NI=NI, DOT=DOT,
                                                  num_warps=W)
        dS = dSr.sum(3) + dSc.sum(3)                                         # the p blocks' parts (linear in p)
        dS[..., -1] += dTp.sum(1).reshape(b, h, nc) + qp.sum((3, 4))         # dT_c from the state pass and from Z_c, at S_{Q-1} = T_c
        dU = dS.flip(-1).cumsum(-1).flip(-1).permute(0, 2, 3, 1).reshape(b, nc * Q, h)[:, :l]      # reverse cumsum inside each chunk, U = dt A
        dx = dt[..., None] * dxt + D[:, None] * gy
        ddt = A * dU + (x * dxt).sum(-1)
        grads = (dx, ddt, (dt * dU).sum((0, 1)), dBp.sum((2, 3)), dCp.sum((2, 3)), (gy * x).sum((0, 1, 3)))
        need = ctx.needs_input_grad
        out = [g if need[i] else None for i, g in enumerate(grads)]
        return (*out, dh0 if has_h0 and need[6] else None, None)


def ssd_scan_triton(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor, h0: Tensor | None = None,
                    chunk: int = DEFAULT_CHUNK) -> tuple[Tensor, Tensor]:
    """Same contract as mamba.ssd.ssd_scan (y in x's dtype, final state (b, h, n, p)); CUDA only, fp32 or fp64, chunk a power of two >= 16."""
    return _SSDKernel.apply(x, dt, A, B, C, D, h0, chunk)
