"""Mamba-2 SSD in Triton, forward and backward: the chunked algorithm of mamba/ssd_spec.py (its CPU specification, tested in fp64 against autograd),
mapped onto a GPU. Optional and separate from everything in v1.1: reached only through SSD_SCANS["kernel"] in mamba/ssd.py; no model uses it.
Needs CUDA and Triton; elsewhere it raises a clear RuntimeError. Design, derivation and memory: notes/SSD_KERNEL_PLAN.md. No speed claims.

Kernels, one program per (batch x head, chunk) unless stated; Q (chunk) a power of two >= 16; n and p padded to powers of two >= 16, at most 128:
  F1 _chunk_state_fwd    Z_c = B^T diag(exp(T_c - S)) xt                          (b, nc, h, n, p)
  F2 _state_pass_fwd     H_in,c+1 = exp(T_c) H_in,c + Z_c, loop over chunks        program per (batch x head, block of n p)
  F3 _chunk_out_fwd      y = (M o C B^T) xt + diag(exp(S)) C H_in,c + D x
  B1 _chunk_dH_bwd       R_c = C^T diag(exp(S)) G
  B2 _state_pass_bwd     Lam_c = R_c + exp(T_c) Lam_c+1, gZ_c = Lam_c+1, dT_c = exp(T_c) <H_in,c, Lam_c+1>, reverse loop over chunks
  B3 _chunk_bwd          dxt, per-head dB and dC, dS of one chunk
The within-chunk cumsum S, its reverse cumsum in backward, and the reductions to dx, ddt, dA, dD, dB, dC are small O(b l h) torch ops.
B and C are shared by the heads: dB, dC are per-head partials summed in torch, so there are no atomics and two runs are bit-identical.
fp32 or fp64 inputs, computed in that precision. fp32 products use tl.dot with input_precision="ieee" (the T4 has no TF32 anyway). fp64 products use
a broadcast-multiply-sum (_mm with DOT=False), for the fp64 tests at small shapes only: everything else in the kernels is the same code.
"""
from __future__ import annotations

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
    def _load_chunk(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, pb, h, c, L, H, N, P, NC, Q: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr):
        """The chunk's x (Q, BP), dt (Q,), B and C (Q, BN), S (Q,) and T (scalar); steps past l load as 0 (S is stored padded)."""
        qs = tl.arange(0, Q)
        ts = c * Q + qs
        tm = ts < L
        ns, ps = tl.arange(0, BN), tl.arange(0, BP)
        row = pb * L + ts
        x = tl.load(x_ptr + (row[:, None] * H + h) * P + ps[None, :], mask=tm[:, None] & (ps < P)[None, :], other=0.0)
        dt = tl.load(dt_ptr + row * H + h, mask=tm, other=0.0)
        bm = tm[:, None] & (ns < N)[None, :]
        Bt = tl.load(B_ptr + row[:, None] * N + ns[None, :], mask=bm, other=0.0)
        Ct = tl.load(C_ptr + row[:, None] * N + ns[None, :], mask=bm, other=0.0)
        s_off = S_ptr + ((pb * H + h) * NC + c) * Q
        S = tl.load(s_off + qs)
        T = tl.load(s_off + Q - 1)
        return x, dt, Bt, Ct, S, T

    @triton.jit
    def _decay_mask(S, Q: tl.constexpr):
        """M_ts = exp(S_t - S_s) for s <= t, else 0; the difference is formed first and masked to -inf above the diagonal, so exp never overflows."""
        qs = tl.arange(0, Q)
        diff = S[:, None] - S[None, :]
        return tl.exp(tl.where(qs[:, None] >= qs[None, :], diff, float("-inf")))

    @triton.jit
    def _np_tile(ptr, base, N, P, BN: tl.constexpr, BP: tl.constexpr):
        """Load an (n, p) state slice at ptr + base, padded to (BN, BP) with zeros."""
        ns, ps = tl.arange(0, BN), tl.arange(0, BP)
        return tl.load(ptr + base + ns[:, None] * P + ps[None, :], mask=(ns < N)[:, None] & (ps < P)[None, :], other=0.0)

    @triton.jit
    def _np_store(ptr, base, v, N, P, BN: tl.constexpr, BP: tl.constexpr):
        ns, ps = tl.arange(0, BN), tl.arange(0, BP)
        tl.store(ptr + base + ns[:, None] * P + ps[None, :], v, mask=(ns < N)[:, None] & (ps < P)[None, :])

    @triton.jit
    def _chunk_state_fwd(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, Z_ptr, L, H, N, P, NC,
                         Q: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr, DOT: tl.constexpr):
        bh, c = tl.program_id(0), tl.program_id(1)
        pb, h = bh // H, bh % H
        x, dt, Bt, Ct, S, T = _load_chunk(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, pb, h, c, L, H, N, P, NC, Q, BN, BP)
        wxt = (tl.exp(T - S) * dt)[:, None] * x                              # diag(w) xt, w_s = exp(T_c - S_s)
        Z = _mm(tl.trans(Bt), wxt, DOT)                                      # (BN, BP)
        _np_store(Z_ptr, ((pb * NC + c) * H + h) * N * P, Z, N, P, BN, BP)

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
                       Q: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr, DOT: tl.constexpr):
        bh, c = tl.program_id(0), tl.program_id(1)
        pb, h = bh // H, bh % H
        x, dt, Bt, Ct, S, T = _load_chunk(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, pb, h, c, L, H, N, P, NC, Q, BN, BP)
        Lm = _decay_mask(S, Q) * _mm(Ct, tl.trans(Bt), DOT)                  # L = M o (C B^T)
        Hc = _np_tile(Hin_ptr, ((pb * (NC + 1) + c) * H + h) * N * P, N, P, BN, BP)
        y = _mm(Lm, dt[:, None] * x, DOT) + tl.exp(S)[:, None] * _mm(Ct, Hc, DOT) + tl.load(D_ptr + h) * x
        ts, ps = c * Q + tl.arange(0, Q), tl.arange(0, BP)
        tl.store(y_ptr + ((pb * L + ts)[:, None] * H + h) * P + ps[None, :], y, mask=(ts < L)[:, None] & (ps < P)[None, :])

    @triton.jit
    def _chunk_dH_bwd(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, gy_ptr, R_ptr, L, H, N, P, NC,
                      Q: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr, DOT: tl.constexpr):
        bh, c = tl.program_id(0), tl.program_id(1)
        pb, h = bh // H, bh % H
        x, dt, Bt, Ct, S, T = _load_chunk(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, pb, h, c, L, H, N, P, NC, Q, BN, BP)
        G, _, _, _, _, _ = _load_chunk(gy_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, pb, h, c, L, H, N, P, NC, Q, BN, BP)
        R = _mm(tl.trans(tl.exp(S)[:, None] * Ct), G, DOT)                   # C^T diag(exp(S)) G
        _np_store(R_ptr, ((pb * NC + c) * H + h) * N * P, R, N, P, BN, BP)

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
    def _chunk_bwd(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, gy_ptr, Hin_ptr, gZ_ptr, dxt_ptr, dB_ptr, dC_ptr, dS_ptr, L, H, N, P, NC,
                   Q: tl.constexpr, BN: tl.constexpr, BP: tl.constexpr, DOT: tl.constexpr):
        bh, c = tl.program_id(0), tl.program_id(1)
        pb, h = bh // H, bh % H
        x, dt, Bt, Ct, S, T = _load_chunk(x_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, pb, h, c, L, H, N, P, NC, Q, BN, BP)
        G, _, _, _, _, _ = _load_chunk(gy_ptr, dt_ptr, B_ptr, C_ptr, S_ptr, pb, h, c, L, H, N, P, NC, Q, BN, BP)
        Hc = _np_tile(Hin_ptr, ((pb * (NC + 1) + c) * H + h) * N * P, N, P, BN, BP)
        gZ = _np_tile(gZ_ptr, ((pb * NC + c) * H + h) * N * P, N, P, BN, BP)
        xt = dt[:, None] * x
        eS, w = tl.exp(S), tl.exp(T - S)
        M = _decay_mask(S, Q)
        CB = _mm(Ct, tl.trans(Bt), DOT)
        # intra-chunk term y1 = (M o C B^T) xt
        dxt = _mm(tl.trans(M * CB), G, DOT)
        Pm = M * _mm(G, tl.trans(xt), DOT)
        dC = _mm(Pm, Bt, DOT)
        dB = _mm(tl.trans(Pm), Ct, DOT)
        Pf = Pm * CB
        dS = tl.sum(Pf, axis=1) - tl.sum(Pf, axis=0)
        # carried-state term y2_t = exp(S_t) C_t^T H_in,c
        GH = _mm(G, tl.trans(Hc), DOT)                                       # (Q, BN): row t is H_in,c G_t
        dC += eS[:, None] * GH
        dS += eS * tl.sum(GH * Ct, axis=1)
        # chunk state Z_c = B^T diag(w) xt, adjoint gZ_c
        BgZ = _mm(Bt, gZ, DOT)                                               # (Q, BP)
        dxt += w[:, None] * BgZ
        dB += w[:, None] * _mm(xt, tl.trans(gZ), DOT)
        q = w * tl.sum(BgZ * xt, axis=1)
        qs = tl.arange(0, Q)
        dS = dS - q + tl.where(qs == Q - 1, tl.sum(q, axis=0), 0.0)          # dT_c from Z_c, added at S_{Q-1} = T_c
        ts = c * Q + qs
        tm = ts < L
        ns, ps = tl.arange(0, BN), tl.arange(0, BP)
        row = pb * L + ts
        tl.store(dxt_ptr + (row[:, None] * H + h) * P + ps[None, :], dxt, mask=tm[:, None] & (ps < P)[None, :])
        nm = tm[:, None] & (ns < N)[None, :]
        tl.store(dB_ptr + (row[:, None] * H + h) * N + ns[None, :], dB, mask=nm)
        tl.store(dC_ptr + (row[:, None] * H + h) * N + ns[None, :], dC, mask=nm)
        tl.store(dS_ptr + (bh * NC + c) * Q + qs, dS)


def _width(k: int) -> int:
    return max(16, 1 << (k - 1).bit_length())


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
        BN, BP, DOT = _width(n), _width(p), dtype == torch.float32
        BLK = min(1024, _width(n * p))
        with torch.cuda.device(x.device):
            Z = torch.empty(b, nc, h, n, p, device=x.device, dtype=dtype)
            _chunk_state_fwd[(b * h, nc)](x, dt, B, C, S, Z, l, h, n, p, nc, Q=Q, BN=BN, BP=BP, DOT=DOT, num_warps=4)
            Hin = torch.empty(b, nc + 1, h, n, p, device=x.device, dtype=dtype)
            h0c = None if h0 is None else h0.to(dtype).contiguous()
            _state_pass_fwd[(b * h, triton.cdiv(n * p, BLK))](Z, S, h0c if h0c is not None else Z, Hin, h, n * p, nc, Q=Q, HAS_H0=h0 is not None, BLK=BLK)
            y = torch.empty_like(x)
            _chunk_out_fwd[(b * h, nc)](x, dt, B, C, S, D, Hin, y, l, h, n, p, nc, Q=Q, BN=BN, BP=BP, DOT=DOT, num_warps=4)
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
        BN, BP, DOT = _width(n), _width(p), dtype == torch.float32
        BLK = min(1024, _width(n * p))
        NBLK = triton.cdiv(n * p, BLK)
        gy = torch.zeros_like(x) if gy is None else gy.to(dtype).contiguous()
        gH = torch.zeros(b, h, n, p, device=x.device, dtype=dtype) if gH is None else gH.to(dtype).contiguous()
        f = dict(device=x.device, dtype=dtype)
        with torch.cuda.device(x.device):
            R = torch.empty(b, nc, h, n, p, **f)
            _chunk_dH_bwd[(b * h, nc)](x, dt, B, C, S, gy, R, l, h, n, p, nc, Q=Q, BN=BN, BP=BP, DOT=DOT, num_warps=4)
            gZ, dTp, dh0 = torch.empty(b, nc, h, n, p, **f), torch.empty(b * h, NBLK, nc, **f), torch.empty(b, h, n, p, **f)
            _state_pass_bwd[(b * h, NBLK)](R, S, Hin, gH, gZ, dTp, dh0, h, n * p, nc, NBLK, Q=Q, BLK=BLK)
            dxt, dB_h, dC_h, dS = torch.empty(b, l, h, p, **f), torch.empty(b, l, h, n, **f), torch.empty(b, l, h, n, **f), torch.empty(b, h, nc, Q, **f)
            _chunk_bwd[(b * h, nc)](x, dt, B, C, S, gy, Hin, gZ, dxt, dB_h, dC_h, dS, l, h, n, p, nc, Q=Q, BN=BN, BP=BP, DOT=DOT, num_warps=4)
        dS[..., -1] += dTp.sum(1).reshape(b, h, nc)                          # dT_c from the state pass, at S_{Q-1} = T_c
        dU = dS.flip(-1).cumsum(-1).flip(-1).permute(0, 2, 3, 1).reshape(b, nc * Q, h)[:, :l]      # reverse cumsum inside each chunk, U = dt A
        dx = dt[..., None] * dxt + D[:, None] * gy
        ddt = A * dU + (x * dxt).sum(-1)
        grads = (dx, ddt, (dt * dU).sum((0, 1)), dB_h.sum(2), dC_h.sum(2), (gy * x).sum((0, 1, 3)))
        need = ctx.needs_input_grad
        out = [g if need[i] else None for i, g in enumerate(grads)]
        return (*out, dh0 if has_h0 and need[6] else None, None)


def ssd_scan_triton(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor, h0: Tensor | None = None,
                    chunk: int = DEFAULT_CHUNK) -> tuple[Tensor, Tensor]:
    """Same contract as mamba.ssd.ssd_scan (y in x's dtype, final state (b, h, n, p)); CUDA only, fp32 or fp64, chunk a power of two >= 16."""
    return _SSDKernel.apply(x, dt, A, B, C, D, h0, chunk)
