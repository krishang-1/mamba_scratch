"""Sequential reference for the selective scan (S6). Slow on purpose.

Every faster backend (Phase 2 PyTorch scan, Phase 3 kernel) is tested against this file, so it
stays a literal transcription of the equations. Equation numbers refer to Gu & Dao 2023.

Shapes, as in Algorithm 2:  b batch, l time, d channel (d_inner), n state
    x, delta : (b, l, d)      A : (d, n), negative      D : (d,)
    B, C     : (b, l, n)      h : (b, d, n)

Continuous system, one independent copy per channel d, with diagonal A:
    h'(t) = A h(t) + B x(t)          y(t) = C h(t) + D x(t)                      (Eq. 1)

Discretisation. Hold x constant over a step of length delta and integrate exactly:
    h(t+delta) = exp(delta A) h(t)  +  [ integral_0^delta exp(s A) ds ] B x
    A_bar = exp(delta A)             B_bar = A^-1 (exp(delta A) - 1) B           (Eq. 4, ZOH)

Expanding B_bar in z = delta*A gives delta*B * (1 + z/2 + ...). Keeping only the first term,
    B_bar ~= delta B                                                             ("euler")
is what the official code computes. The paper's text does not mention this approximation.
"""
from __future__ import annotations

import torch
from torch import Tensor


def scan_dtype(x: Tensor) -> torch.dtype:
    """dtype the recurrence runs in: never below fp32 (fp64 stays fp64 for gradcheck)."""
    return torch.promote_types(x.dtype, torch.float32)


def discretize(delta: Tensor, A: Tensor, B: Tensor, b_disc: str = "euler") -> tuple[Tensor, Tensor]:
    """One time step. delta (b, d), A (d, n), B (b, n) -> A_bar, B_bar, both (b, d, n)."""
    delta = delta.unsqueeze(-1)           # (b, d, 1)
    B = B.unsqueeze(1)                    # (b, 1, n): B is shared by all channels
    A_bar = torch.exp(delta * A)
    if b_disc == "euler":
        B_bar = delta * B
    elif b_disc == "zoh":
        # expm1, not exp(.) - 1: for delta*A ~ 1e-3 the subtraction loses ~3 digits in fp32.
        B_bar = torch.expm1(delta * A) / A * B
    else:
        raise ValueError(f"unknown b_disc {b_disc!r}")
    return A_bar, B_bar


def ssm_step(x: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor, h: Tensor,
             b_disc: str = "euler") -> tuple[Tensor, Tensor]:
    """One recurrence step (Eq. 2). x, delta (b, d); B, C (b, n); h (b, d, n) -> y (b, d), h."""
    A_bar, B_bar = discretize(delta, A, B, b_disc)
    h = A_bar * h + B_bar * x.unsqueeze(-1)          # h_t = A_bar_t h_{t-1} + B_bar_t x_t
    y = (h * C.unsqueeze(1)).sum(-1) + D * x         # y_t = C_t h_t + D x_t
    return y, h


def selective_scan_ref(x: Tensor, delta: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor,
                       h0: Tensor | None = None, b_disc: str = "euler") -> tuple[Tensor, Tensor]:
    """Scan over time. Returns y (b, l, d) in x's dtype and the final state (b, d, n)."""
    b, l, d = x.shape
    dtype = scan_dtype(x)
    with torch.autocast(device_type=x.device.type, enabled=False):
        xs, delta, A, B, C, D = (t.to(dtype) for t in (x, delta, A, B, C, D))
        h = xs.new_zeros(b, d, A.shape[-1]) if h0 is None else h0.to(dtype)
        ys = []
        for t in range(l):
            y, h = ssm_step(xs[:, t], delta[:, t], A, B[:, t], C[:, t], D, h, b_disc)
            ys.append(y)
        return torch.stack(ys, dim=1).to(x.dtype), h
