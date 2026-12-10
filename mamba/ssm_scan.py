"""Chunked selective scan in plain PyTorch, with a hand-written backward.

Same contract as selective_scan_ref (see mamba/ssm_ref.py). Per state component,
    h_t = a_t h_{t-1} + b_t,    a_t = exp(delta_t A),   b_t = g_t B_t x_t,
with g = delta (euler) or expm1(delta A)/A (zoh).

Forward. (a, b) pairs compose associatively: (a2,b2) o (a1,b1) = (a2 a1, a2 b1 + b2). Inside a chunk of K
steps the prefixes come from recursive doubling (log2 K rounds, all steps in parallel). Only products of
numbers in (0, 1] are formed, so nothing overflows; underflow to 0 is the correct limit. We never use
exp(S_t) * cumsum(exp(-S_s) b_s), whose exp(-S_s) overflows once |S| > 88.
Chunks run one after another and pass their last state on, so only the state at each chunk boundary
(b, l/K, d, n) is kept for backward, not every state (b, l, d, n).

Backward. lam_t = dLoss/dh_t (total) obeys lam_t = gy_t C_t + a_{t+1} lam_{t+1}: the same recurrence in
reverse time, so the same primitive is reused on flipped tensors. Chunks are visited last to first; each
recomputes its states from the saved boundary state, and passes a_0 lam_0 (its dLoss/dh0) to the previous
chunk as the extra gradient on that chunk's final state. Per-input formulas are in PLAN.md, Stage 1.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable

from .ssm_ref import scan_dtype

DEFAULT_CHUNK = 64   # see PROJECT_LOG.md: chosen from a CPU timing sweep


def _linear_scan(a: Tensor, b: Tensor, h0: Tensor) -> Tensor:
    """All states of h_t = a_t h_{t-1} + b_t along dim 1, starting from h0. a, b (B, K, ...), h0 (B, ...)."""
    K = a.shape[1]
    s = 1
    while s < K:  # Hillis-Steele doubling; out of place, each round reads only the previous round
        b = torch.cat([b[:, :s], a[:, s:] * b[:, :-s] + b[:, s:]], dim=1)
        a = torch.cat([a[:, :s], a[:, s:] * a[:, :-s]], dim=1)
        s *= 2
    return a * h0.unsqueeze(1) + b       # a is now the product a_t ... a_1, b the scan from h0 = 0


_PHI_TERMS = 13   # series through z^12 (k up to 13); the first omitted term is below 1e-14 relative at |z| = 0.2


def _phi(z: Tensor) -> Tensor:
    """(z e^z - expm1(z)) / z^2 = sum_{k>=2} (k-1)/k! z^(k-2). The direct form cancels badly near 0."""
    small = z.abs() < 0.2
    zs = torch.where(small, torch.ones_like(z), z)   # keep the unused direct branch finite
    direct = (zs * torch.exp(zs) - torch.expm1(zs)) / (zs * zs)
    series = torch.zeros_like(z)
    for k in range(_PHI_TERMS + 1, 1, -1):          # Horner, highest power first
        series = series * z + (k - 1) / math.factorial(k)
    return torch.where(small, series, direct)


def _gain(delta: Tensor, A: Tensor, b_disc: str) -> Tensor:
    """g with B_bar = g B. delta (b,K,d,1), A (d,n). Shape (b,K,d,1) or (b,K,d,n)."""
    if b_disc == "euler":
        return delta
    if b_disc == "zoh":
        return torch.expm1(delta * A) / A
    raise ValueError(f"unknown b_disc {b_disc!r}")


def _chunk_forward(x, delta, A, B, h_in, b_disc):
    """x, delta (b,K,d); B (b,K,n); h_in (b,d,n) -> a, g, h (all states). Tensors (b,K,d,n)."""
    dl = delta.unsqueeze(-1)
    a = torch.exp(dl * A)
    g = _gain(dl, A, b_disc)
    h = _linear_scan(a, g * B.unsqueeze(2) * x.unsqueeze(-1), h_in)
    return dl, a, g, h


def _forward_chunks(xs, dl, A, B, C, D, h0, b_disc, chunk):
    """Chunk loop in the scan dtype. Returns y, final state, and the (b, n_chunks, d, n) chunk-start states."""
    b, l, d = xs.shape
    h = xs.new_zeros(b, d, A.shape[-1]) if h0 is None else h0.to(xs.dtype)
    ys, bounds = [], []
    for t0 in range(0, l, chunk):
        sl = slice(t0, min(t0 + chunk, l))
        bounds.append(h)
        _, _, _, hs = _chunk_forward(xs[:, sl], dl[:, sl], A, B[:, sl], h, b_disc)
        ys.append((hs * C[:, sl].unsqueeze(2)).sum(-1) + D * xs[:, sl])
        h = hs[:, -1].clone()   # a view would keep the whole (b,K,d,n) chunk alive until the end
    return torch.cat(ys, dim=1), h, torch.stack(bounds, 1)


class _FastScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, delta, A, B, C, D, h0, b_disc, chunk):
        dtype = scan_dtype(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            xs, dl, A_, B_, C_, D_ = (t.to(dtype) for t in (x, delta, A, B, C, D))
            y, h, bounds = _forward_chunks(xs, dl, A_, B_, C_, D_, h0, b_disc, chunk)
            y = y.to(x.dtype)
        ctx.save_for_backward(x, delta, A, B, C, D, bounds)
        ctx.b_disc, ctx.chunk, ctx.has_h0 = b_disc, chunk, h0 is not None
        ctx.in_dtypes = tuple(t.dtype for t in (x, delta, A, B, C, D))
        ctx.h0_dtype = None if h0 is None else h0.dtype
        return y, h

    @staticmethod
    @once_differentiable      # bounds are saved as constants, so a second derivative would be silently wrong
    def backward(ctx, gy, gh):
        x, delta, A, B, C, D, bounds = ctx.saved_tensors
        b_disc, chunk = ctx.b_disc, ctx.chunk
        dtype = bounds.dtype
        with torch.autocast(device_type=x.device.type, enabled=False):
            xs, dl_all, A_, B_, C_, D_ = (t.to(dtype) for t in (x, delta, A, B, C, D))
            gy = gy.to(dtype)
            b, l, d = xs.shape
            n = A_.shape[-1]
            gh = torch.zeros(b, d, n, dtype=dtype, device=x.device) if gh is None else gh.to(dtype)
            dx, ddelta, dB, dC = (torch.empty_like(t) for t in (xs, xs, B_, C_))
            dA = torch.zeros_like(A_)
            for c in reversed(range(bounds.shape[1])):
                t0 = c * chunk
                sl = slice(t0, min(t0 + chunk, l))
                xc, gyc, Bc, Cc = xs[:, sl], gy[:, sl], B_[:, sl], C_[:, sl]
                h_in = bounds[:, c]
                dl, a, g, h = _chunk_forward(xc, dl_all[:, sl], A_, Bc, h_in, b_disc)
                h_prev = torch.cat([h_in.unsqueeze(1), h[:, :-1]], dim=1)

                # lam in reverse time: u_s = gy C + a'_s u_{s-1}, with a'_0 = 1 and u_{-1} = gh
                a_rev = torch.cat([torch.ones_like(a[:, :1]), a.flip(1)[:, :-1]], dim=1)
                lam = _linear_scan(a_rev, (gyc.unsqueeze(-1) * Cc.unsqueeze(2)).flip(1), gh).flip(1)
                gh = a[:, 0] * lam[:, 0]          # dLoss/dh at this chunk's start = next gh for the earlier chunk

                Bx = Bc.unsqueeze(2) * xc.unsqueeze(-1)       # (b,K,d,n)
                if b_disc == "euler":
                    gprime, p = 1.0, 0.0
                else:
                    gprime, p = a, dl * dl * _phi(dl * A_)
                dx[:, sl] = (lam * g * Bc.unsqueeze(2)).sum(-1) + D_ * gyc
                ddelta[:, sl] = (lam * (A_ * a * h_prev + gprime * Bx)).sum(-1)
                dA += (lam * (dl * a * h_prev + p * Bx)).sum((0, 1))
                dB[:, sl] = (lam * g * xc.unsqueeze(-1)).sum(2)
                dC[:, sl] = (gyc.unsqueeze(-1) * h).sum(2)
            dD = (gy * xs).sum((0, 1))
            dh0 = gh if ctx.has_h0 else None   # after the loop gh = a_1 lam_1 of the first chunk

        grads = [dx, ddelta, dA, dB, dC, dD]
        grads = [None if not need else g_.to(dt)
                 for g_, dt, need in zip(grads, ctx.in_dtypes, ctx.needs_input_grad[:6])]
        if dh0 is not None:
            dh0 = dh0.to(ctx.h0_dtype) if ctx.needs_input_grad[6] else None
        return (*grads, dh0, None, None)


def selective_scan_fast(x: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor,
                        h0: Tensor | None = None, b_disc: str = "euler",
                        chunk: int = DEFAULT_CHUNK) -> tuple[Tensor, Tensor]:
    """Drop-in for selective_scan_ref: y (b, l, d) in x's dtype and the final state (b, d, n), fp32 or wider."""
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    if b_disc not in ("euler", "zoh"):
        raise ValueError(f"unknown b_disc {b_disc!r}")
    return _FastScan.apply(x, delta, A, B, C, D, h0, b_disc, chunk)
