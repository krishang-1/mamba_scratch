"""Mamba-2 SSD, chunked and vectorised in PyTorch: all chunks at once, no Python loop over time or chunks. CPU-tested; no speed claims.

Same layer and shapes as mamba/ssd_ref.py (which holds the derivation and the slow forms this is tested against). With the length padded to a multiple
of the chunk size Q by steps with dt = 0 (decay 1, input 0: the state passes through unchanged), and S the cumulative log decay inside each chunk:

  1. inside each chunk   Y_diag[c, t] = sum_{s <= t in c} exp(S_t - S_s) (C_t . B_s) xt_s                     (masked "attention", Q x Q per chunk)
  2. own chunk state     Z_c = sum_{s in c} exp(S_end,c - S_s) B_s xt_s^T                                    (the state chunk c leaves from its inputs alone)
  3. across chunks       with Z_-1 = H_0 and G = cumsum([0, T_0, T_1, ...]), T_c = S_end,c the log decay of chunk c,
                         the state after k chunks is  sum_{j <= k} exp(G_k - G_j) Z_{j-1}:  one masked product over the C + 1 chunk boundaries,
                         the same 1-semiseparable mask as step 1, one level up
  4. carried state       Y_off[c, t] = exp(S_t) C_t . H_in,c                                                (H_in,c = state entering chunk c)

  y = Y_diag + Y_off + D x; the final state is the state after all C chunks.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor

from .ssd_ref import _prep, _segment_mask
from .ssd_triton import ssd_scan_triton


def ssd_scan(x: Tensor, dt: Tensor, A: Tensor, B: Tensor, C: Tensor, D: Tensor, h0: Tensor | None = None, chunk: int = 64) -> tuple[Tensor, Tensor]:
    """x (b, l, h, p), dt (b, l, h), A (h,) < 0, B and C (b, l, n), D (h,), h0 (b, h, n, p) -> y (b, l, h, p) in x's dtype, final state (b, h, n, p) in >= fp32."""
    if chunk < 1:
        raise ValueError(f"chunk must be >= 1, got {chunk}")
    out_dtype = x.dtype
    x, dt, A, B, C, H0 = _prep(x, dt, A, B, C, h0)
    b, l, h, p = x.shape
    q = min(chunk, l)
    pad = -l % q
    if pad:                                                                    # dt = 0 and x = 0 on the padded steps
        x, dt, B, C = F.pad(x, (0, 0, 0, 0, 0, pad)), F.pad(dt, (0, 0, 0, pad)), F.pad(B, (0, 0, 0, pad)), F.pad(C, (0, 0, 0, pad))
    nc = (l + pad) // q
    xc = x.reshape(b, nc, q, h, p)
    xt = dt.reshape(b, nc, q, h)[..., None] * xc                               # Euler input dt x, as in ssd_ref
    Bc, Cc = B.reshape(b, nc, q, -1), C.reshape(b, nc, q, -1)
    S = torch.cumsum((dt * A).reshape(b, nc, q, h), dim=2).permute(0, 3, 1, 2)   # (b, h, c, q)
    M = _segment_mask(S)                                                       # (b, h, c, q, q)
    y = torch.einsum("bhcts,bcts,bcshp->bcthp", M, torch.einsum("bctn,bcsn->bcts", Cc, Bc), xt)          # 1. inside chunks
    Z = torch.einsum("bhcs,bcsn,bcshp->bchnp", torch.exp(S[..., -1:] - S), Bc, xt)                       # 2. own chunk states
    G = F.pad(torch.cumsum(S[..., -1], dim=-1), (1, 0))                        # (b, h, c + 1): log decay from the start to each chunk boundary
    W = _segment_mask(G)                                                       # (b, h, c + 1, c + 1)
    H = torch.einsum("bhkj,bjhnp->bkhnp", W, torch.cat([H0[:, None], Z], dim=1))                         # 3. state at every boundary
    y = y + torch.einsum("bhct,bctn,bchnp->bcthp", torch.exp(S), Cc, H[:, :-1])                          # 4. carried state
    y = y.reshape(b, nc * q, h, p)[:, :l] + D[None, None, :, None] * x[:, :l]
    return y.to(out_dtype), H[:, -1]


# SCANS-style registry for the SSD layer, separate from mamba.ssm.SCANS (no model uses SSD): "torch" is ssd_scan above, "kernel" the Triton
# kernels of mamba/ssd_triton.py (CUDA only), which must agree with it.
SSD_SCANS = {"torch": ssd_scan, "kernel": ssd_scan_triton}
