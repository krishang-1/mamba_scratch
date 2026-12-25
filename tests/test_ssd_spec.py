"""mamba/ssd_spec.py (the CPU specification of the SSD Triton kernels, hand-written backward) against autograd through mamba/ssd.py, fp64."""
import pytest
import torch

from mamba import ssd_spec
from mamba.ssd import ssd_scan
from test_ssd_ref import inputs, rel

F64 = torch.float64
NAMES = ["x", "dt", "A", "B", "C", "D", "h0"]


def autograd_grads(base, h0, gy, gH, chunk):
    ins = [t.clone().requires_grad_() for t in (*base, h0)]
    y, H = ssd_scan(*ins, chunk=chunk)
    torch.autograd.backward([y, H], [gy, gH])
    return y.detach(), H.detach(), [t.grad for t in ins]


@pytest.mark.parametrize("shape,chunk", [((2, 23, 3, 4, 5), 8), ((2, 23, 3, 4, 5), 23), ((2, 23, 3, 4, 5), 64), ((1, 1, 1, 1, 1), 16),
                                         ((2, 40, 2, 3, 2), 1), ((3, 50, 2, 6, 4), 7), ((1, 64, 2, 5, 3), 16)])
@pytest.mark.parametrize("final_grad", [True, False])
def test_forward_and_hand_written_backward_equal_autograd(shape, chunk, final_grad):
    b, l, h, p, n = shape
    base = inputs(b, l, h, p, n)
    h0 = torch.randn(b, h, n, p, dtype=F64)
    gy = torch.randn(b, l, h, p, dtype=F64)
    gH = torch.randn(b, h, n, p, dtype=F64) if final_grad else torch.zeros(b, h, n, p, dtype=F64)
    y0, H0, g0 = autograd_grads(base, h0, gy, gH, chunk)
    y, H, saved = ssd_spec.forward(*base, h0, chunk=chunk)
    assert rel(y, y0) < 1e-12 and rel(H, H0) < 1e-12
    g = ssd_spec.backward(gy, gH if final_grad else None, *base, saved, chunk=chunk)
    for name, a, r in zip(NAMES, g, g0):
        assert a.shape == r.shape, name
        assert rel(a, r) < 1e-10, f"{name}: {rel(a, r):.2e}"


def test_fast_decay_stays_finite_fp64():
    """Cumulative log decay about -1e4: every exponent in forward and backward is <= 0, so nothing overflows."""
    base = list(inputs(1, 300, 2, 3, 4))
    base[1] = base[1] * 20
    gy, gH = torch.randn(1, 300, 2, 3, dtype=F64), torch.randn(1, 2, 4, 3, dtype=F64)
    h0 = torch.randn(1, 2, 4, 3, dtype=F64)
    _, _, g0 = autograd_grads(base, h0, gy, gH, 64)
    _, _, saved = ssd_spec.forward(*base, h0, chunk=64)
    for name, a, r in zip(NAMES, ssd_spec.backward(gy, gH, *base, saved, chunk=64), g0):
        assert torch.isfinite(a).all() and rel(a, r) < 1e-10, name


def test_state_pass_and_adjoint_are_the_recurrence_and_its_transpose():
    """<Lam_0, H0> + sum_c <gZ_c, Z_c> = <gH, H_final> + sum_c <R_c, H_in,c>: the adjoint pass is the transpose of the linear map (H0, Z) -> (H_in)."""
    b, nc, h, n, p = 2, 5, 3, 4, 2
    T = -torch.rand(b, h, nc, dtype=F64) * 3
    Z, H0 = torch.randn(b, nc, h, n, p, dtype=F64), torch.randn(b, h, n, p, dtype=F64)
    R, gH = torch.randn(b, nc, h, n, p, dtype=F64), torch.randn(b, h, n, p, dtype=F64)
    Hin = ssd_spec.state_pass(Z, T, H0)
    Lam, _ = ssd_spec.adjoint_pass(R, T, Hin, gH)
    lhs = (Lam[:, 0] * H0).sum() + (Lam[:, 1:] * Z).sum()
    rhs = (gH * Hin[:, -1]).sum() + (R * Hin[:, :-1]).sum()
    assert abs(lhs - rhs) < 1e-12 * abs(rhs)


# The tiled kernels (B20): the CPU mirror of every program, against autograd through ssd_scan, fp64. (b, l, h, p, n, chunk, bq, bp): the kernel's
# own tile sizes (bq 32, bp 32) at shapes where Q and p span several blocks, and small tiles so many blocks meet in one chunk.
TILED = [(2, 100, 3, 8, 5, 32, 32, 32), (2, 257, 2, 64, 16, 64, 32, 32), (1, 300, 2, 40, 16, 128, 32, 32), (1, 1, 1, 1, 1, 16, 16, 32),
         (2, 37, 2, 4, 3, 64, 32, 32), (2, 70, 2, 7, 3, 32, 8, 3), (1, 45, 3, 5, 4, 16, 4, 2)]


@pytest.mark.parametrize("shape", TILED)
@pytest.mark.parametrize("with_h0,final_grad", [(True, True), (False, False)])
def test_tiled_kernels_equal_autograd(shape, with_h0, final_grad):
    b, l, h, p, n, chunk, bq, bp = shape
    base = inputs(b, l, h, p, n)
    h0 = torch.randn(b, h, n, p, dtype=F64) if with_h0 else torch.zeros(b, h, n, p, dtype=F64)
    gy = torch.randn(b, l, h, p, dtype=F64)
    gH = torch.randn(b, h, n, p, dtype=F64) if final_grad else torch.zeros(b, h, n, p, dtype=F64)
    y0, H0, g0 = autograd_grads(base, h0, gy, gH, chunk)
    y, H, Hin = ssd_spec.tiled_forward(*base, h0 if with_h0 else None, chunk=chunk, bq=bq, bp=bp)
    assert rel(y, y0) < 1e-12 and rel(H, H0) < 1e-12
    g = ssd_spec.tiled_backward(gy, gH if final_grad else None, *base, Hin, chunk=chunk, bq=bq, bp=bp)
    for name, a, r in zip(NAMES, g, g0):
        assert a.shape == r.shape, name
        if r.abs().max() == 0:                                         # an exactly zero gradient (B19): require exactly zero
            assert (a == 0).all(), name
        else:
            assert rel(a, r) < 1e-10, f"{name}: {rel(a, r):.2e}"


@pytest.mark.parametrize("p,chunk,bq", [(1, 16, 16), (1, 64, 32), (40, 64, 32), (3, 128, 32)])
def test_tiled_backward_gives_exactly_zero_dA_where_A_has_no_effect(p, chunk, bq):
    """B22 (2026-12-25). At l = 1 without h0, y and the final state do not depend on A (the only decay is exp(S_0 - S_0) = 1), so dA is exactly 0
    for every input; the fp64 reference gives 0. The kernel's fp32 arithmetic must give exactly 0 too: the diagonal term may not enter dS as +v and
    -v in separately rounded partials (the old code left 1.2e-10 on the T4 and in this mirror). fp32, the kernel's dtype; 20 draws per shape."""
    F32 = torch.float32
    for seed in range(20):
        torch.manual_seed(seed)
        x, dt, A, B, C, D = [t.to(F32) for t in inputs(1, 1, 2, p, 3)]
        gy, gH = torch.randn(1, 1, 2, p), torch.randn(1, 2, 3, p)
        y, H, Hin = ssd_spec.tiled_forward(x, dt, A, B, C, D, None, chunk=chunk, bq=bq)
        dA = ssd_spec.tiled_backward(gy, gH, x, dt, A, B, C, D, Hin, chunk=chunk, bq=bq)[2]
        assert (dA == 0).all(), (seed, dA.tolist())
