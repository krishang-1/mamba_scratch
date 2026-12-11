"""Per-lane specification of the GPU kernel, as plain Python loops (CPU, any dtype, slow).

One lane = one (batch, channel) pair with its n states. Lanes never interact except through the sums over
channels (dB, dC) and over batch and time (dA, dD). The kernel does exactly this arithmetic with the state
in registers; this file exists so the kernel's algorithm is checked on CPU in fp64 before any GPU is involved.

    forward : state h (n,) in a register; at every chunk start save h in `bounds`; y_t = C_t . h_t + D x_t
    backward: for chunks last to first: recompute h_prev for every step of the chunk into a scratch (K, n)
              from the saved boundary, then walk the chunk backwards carrying  carry = a_{t+1} lam_{t+1}.
    outputs : dx, ddelta, dh0 per lane; dB, dC are sums over channels; dA, dD sums over batch (and time).
"""
from __future__ import annotations

import math

import torch

from .ssm_ref import scan_dtype
from .ssm_scan import _phi


def _gain_and_grads(dt, A, a, b_disc):
    """g (B_bar = g B), g' = dg/ddelta, p = dg/dA, each (n,)."""
    if b_disc == "euler":
        return dt.expand_as(A), torch.ones_like(A), torch.zeros_like(A)
    z = dt * A
    return torch.expm1(z) / A, a, dt * dt * _phi(z)


def lanes_forward(x, delta, A, B, C, D, h0=None, b_disc="euler", chunk=64):
    """Returns y (b, l, d), h_last (b, d, n), bounds (b, n_chunks, d, n)."""
    dtype = scan_dtype(x)
    x, delta, A, B, C, D = (t.to(dtype) for t in (x, delta, A, B, C, D))
    b, l, d = x.shape
    n = A.shape[1]
    y = torch.empty(b, l, d, dtype=dtype)
    h_last = torch.empty(b, d, n, dtype=dtype)
    bounds = torch.empty(b, -(-l // chunk), d, n, dtype=dtype)
    for i in range(b):
        for j in range(d):
            h = torch.zeros(n, dtype=dtype) if h0 is None else h0[i, j].to(dtype)
            for t in range(l):
                if t % chunk == 0:
                    bounds[i, t // chunk, j] = h
                dt = delta[i, t, j]
                a = torch.exp(dt * A[j])
                g, _, _ = _gain_and_grads(dt, A[j], a, b_disc)
                h = a * h + g * B[i, t] * x[i, t, j]
                y[i, t, j] = (h * C[i, t]).sum() + D[j] * x[i, t, j]
            h_last[i, j] = h
    return y, h_last, bounds


def lanes_backward(gy, gh, x, delta, A, B, C, D, bounds, b_disc="euler", chunk=64, has_h0=True):
    """Gradients (dx, ddelta, dA, dB, dC, dD, dh0), accumulated lane by lane in the kernel's order."""
    dtype = bounds.dtype
    x, delta, A, B, C, D, gy = (t.to(dtype) for t in (x, delta, A, B, C, D, gy))
    b, l, d = x.shape
    n = A.shape[1]
    dx, ddelta = torch.zeros_like(x), torch.zeros_like(x)
    dB, dC = torch.zeros_like(B), torch.zeros_like(C)     # the kernel accumulates these across lanes with atomics
    dA_part = torch.zeros(b, d, n, dtype=dtype)           # per-lane partials, reduced over b afterwards
    dD_part = torch.zeros(b, d, dtype=dtype)
    dh0 = torch.zeros(b, d, n, dtype=dtype)
    for i in range(b):
        for j in range(d):
            carry = gh[i, j].to(dtype)                     # a_{t+1} lam_{t+1}, or the gradient on h_last
            for c in reversed(range(bounds.shape[1])):
                t0 = c * chunk
                klen = min(chunk, l - t0)
                scratch = torch.empty(klen, n, dtype=dtype)   # state before each step of the chunk
                h = bounds[i, c, j]
                for k in range(klen):
                    scratch[k] = h
                    dt = delta[i, t0 + k, j]
                    a = torch.exp(dt * A[j])
                    g, _, _ = _gain_and_grads(dt, A[j], a, b_disc)
                    h = a * h + g * B[i, t0 + k] * x[i, t0 + k, j]
                for k in reversed(range(klen)):
                    t = t0 + k
                    dt, xt, gyt = delta[i, t, j], x[i, t, j], gy[i, t, j]
                    a = torch.exp(dt * A[j])
                    g, gp, p = _gain_and_grads(dt, A[j], a, b_disc)
                    h_prev = scratch[k]
                    h_t = a * h_prev + g * B[i, t] * xt
                    lam = gyt * C[i, t] + carry
                    dx[i, t, j] = (lam * g * B[i, t]).sum() + D[j] * gyt
                    ddelta[i, t, j] = (lam * (A[j] * a * h_prev + gp * B[i, t] * xt)).sum()
                    dA_part[i, j] += lam * (dt * a * h_prev + p * B[i, t] * xt)
                    dB[i, t] += lam * g * xt
                    dC[i, t] += gyt * h_t
                    dD_part[i, j] += gyt * xt
                    carry = a * lam
            dh0[i, j] = carry
    return dx, ddelta, dA_part.sum(0), dB, dC, dD_part.sum(0), (dh0 if has_h0 else None)
