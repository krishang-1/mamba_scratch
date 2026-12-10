"""Mamba-2 state-space duality (Dao & Gu 2024, arXiv 2405.21060), reference forms on CPU. No speed claims.

Layer with a scalar decay per head (the paper's "scalar-times-identity A"): heads h, head width p, state size n.
Per head and time step, with a_t = exp(dt_t A_h) in (0, 1] and xt_t = dt_t x_t (the Euler B_bar = dt B of mamba/ssm_ref.py):

    recurrent   H_t = a_t H_{t-1} + B_t xt_t^T          H_t in R^{n x p}
                y_t = C_t^T H_t + D x_t

Unrolling, H_t = sum_{s<=t} (a_{s+1} ... a_t) B_s xt_s^T + (a_1 ... a_t) H_0, so with S_t = sum_{r<=t} log a_r

    quadratic   y = (M o (C B^T)) xt + D x     M_ts = exp(S_t - S_s) for s <= t, else 0      (all t, s at once)

M is 1-semiseparable: every block strictly below the diagonal has rank 1 (exp(S_t) exp(-S_s)), and M o (C B^T) is
masked "attention" with scores C_t . B_s. The exponent S_t - S_s is formed as a difference of cumulative sums and
is <= 0 on the kept entries, so nothing overflows (exp(-S_s) alone would).

    chunked     split time into chunks of Q. Inside a chunk use the quadratic form (cost Q^2). Between chunks only the
                n x p state moves, by the recurrence  H_c = exp(S_end,c - S_end,c-1) H_{c-1} + sum_{s in c} exp(S_end,c - S_s) B_s xt_s^T.
                Chunk c's output adds the carried state: exp(S_t - S_end,c-1) C_t^T H_{c-1}.

Shapes: x (b, l, h, p); dt (b, l, h); A (h,) negative; B, C (b, l, n) shared by all heads; D (h,); state (b, h, n, p).
"""
from __future__ import annotations

import torch
from torch import Tensor


def _prep(x, dt, A, B, C, h0):
    dtype = torch.promote_types(x.dtype, torch.float32)
    x, dt, A, B, C = (t.to(dtype) for t in (x, dt, A, B, C))
    b, l, h, p = x.shape
    h0 = x.new_zeros(b, h, B.shape[-1], p) if h0 is None else h0.to(dtype)
    return x, dt, A, B, C, h0


def ssd_recurrent(x, dt, A, B, C, D, h0=None) -> tuple[Tensor, Tensor]:
    """Sequential form. Returns y (b, l, h, p) and the final state (b, h, n, p)."""
    out_dtype = x.dtype
    x, dt, A, B, C, H = _prep(x, dt, A, B, C, h0)
    ys = []
    for t in range(x.shape[1]):
        a = torch.exp(dt[:, t] * A)                                           # (b, h)
        xt = dt[:, t, :, None] * x[:, t]                                      # (b, h, p)
        H = a[:, :, None, None] * H + B[:, t, None, :, None] * xt[:, :, None, :]
        ys.append(torch.einsum("bn,bhnp->bhp", C[:, t], H) + D[None, :, None] * x[:, t])
    return torch.stack(ys, 1).to(out_dtype), H


def _segment_mask(S: Tensor) -> Tensor:
    """exp(S_t - S_s) for s <= t else 0. S (..., q) cumulative log decay -> (..., q, q). Differences first, then exp."""
    diff = S[..., :, None] - S[..., None, :]
    q = S.shape[-1]
    keep = torch.tril(torch.ones(q, q, dtype=torch.bool, device=S.device))
    return torch.exp(torch.where(keep, diff, diff.new_full((), float("-inf"))))


def ssd_quadratic(x, dt, A, B, C, D, h0=None) -> tuple[Tensor, Tensor]:
    """One masked matrix product over the whole sequence: O(l^2). Returns y and the final state."""
    out_dtype = x.dtype
    x, dt, A, B, C, H0 = _prep(x, dt, A, B, C, h0)
    S = torch.cumsum(dt * A, dim=1).transpose(1, 2)                           # (b, h, l)
    xt = dt[..., None] * x                                                    # (b, l, h, p)
    M = _segment_mask(S)                                                      # (b, h, l, l)
    scores = torch.einsum("btn,bsn->bts", C, B)                               # C_t . B_s
    y = torch.einsum("bhts,bts,bshp->bthp", M, scores, xt)
    y = y + torch.einsum("bht,btn,bhnp->bthp", torch.exp(S), C, H0)           # contribution of the initial state
    y = y + D[None, None, :, None] * x
    decay_to_end = torch.exp(S[..., -1:] - S)                                 # (b, h, l)
    H = torch.exp(S[..., -1])[..., None, None] * H0 + torch.einsum("bhs,bsn,bshp->bhnp", decay_to_end, B, xt)
    return y.to(out_dtype), H


def ssd_chunked(x, dt, A, B, C, D, h0=None, chunk: int = 16) -> tuple[Tensor, Tensor]:
    """Quadratic inside chunks, recurrence over chunk states between them. Returns y and the final state."""
    out_dtype = x.dtype
    x, dt, A, B, C, H = _prep(x, dt, A, B, C, h0)
    ys = []
    for t0 in range(0, x.shape[1], chunk):
        sl = slice(t0, t0 + chunk)                                            # the last chunk may be shorter
        xc, dtc, Bc, Cc = x[:, sl], dt[:, sl], B[:, sl], C[:, sl]
        S = torch.cumsum(dtc * A, dim=1).transpose(1, 2)                      # (b, h, q), relative to the chunk start
        xt = dtc[..., None] * xc
        M = _segment_mask(S)
        y = torch.einsum("bhts,bts,bshp->bthp", M, torch.einsum("btn,bsn->bts", Cc, Bc), xt)       # inside the chunk
        y = y + torch.einsum("bht,btn,bhnp->bthp", torch.exp(S), Cc, H)                              # carried state
        ys.append(y + D[None, None, :, None] * xc)
        H = (torch.exp(S[..., -1])[..., None, None] * H
             + torch.einsum("bhs,bsn,bshp->bhnp", torch.exp(S[..., -1:] - S), Bc, xt))               # state at chunk end
    return torch.cat(ys, 1).to(out_dtype), H
