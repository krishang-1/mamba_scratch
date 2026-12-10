"""The three SSD forms agree with each other and with the repo's selective scan (the ground truth)."""
import pytest
import torch

from mamba.ssd_ref import _segment_mask, ssd_chunked, ssd_quadratic, ssd_recurrent
from mamba.ssm_ref import selective_scan_ref

F64 = torch.float64


def inputs(b=2, l=23, h=3, p=4, n=5, dtype=F64):
    x = torch.randn(b, l, h, p, dtype=dtype)
    dt = torch.exp(torch.empty(b, l, h, dtype=dtype).uniform_(-5.0, 0.0))
    A = -torch.exp(torch.empty(h, dtype=dtype).uniform_(-1.0, 2.0))
    B, C = torch.randn(b, l, n, dtype=dtype), torch.randn(b, l, n, dtype=dtype)
    D = torch.randn(h, dtype=dtype)
    return x, dt, A, B, C, D


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def test_recurrent_equals_the_repos_selective_scan():
    """Heads with scalar A: same as a selective scan whose channels are (head, p) and whose A is constant over n."""
    b, l, h, p, n = 2, 17, 3, 4, 5
    x, dt, A, B, C, D = inputs(b, l, h, p, n)
    y, H = ssd_recurrent(x, dt, A, B, C, D)
    xs = x.reshape(b, l, h * p)
    delta = dt[..., None].expand(b, l, h, p).reshape(b, l, h * p)
    A_full = A[:, None, None].expand(h, p, n).reshape(h * p, n)
    D_full = D[:, None].expand(h, p).reshape(h * p)
    y_ref, h_ref = selective_scan_ref(xs, delta, A_full, B, C, D_full, b_disc="euler")
    torch.testing.assert_close(y.reshape(b, l, h * p), y_ref, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(H.transpose(-1, -2).reshape(b, h * p, n), h_ref, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("with_h0", [False, True])
def test_quadratic_equals_recurrent(with_h0):
    x, dt, A, B, C, D = inputs()
    h0 = torch.randn(2, 3, 5, 4, dtype=F64) if with_h0 else None
    y0, H0 = ssd_recurrent(x, dt, A, B, C, D, h0)
    y1, H1 = ssd_quadratic(x, dt, A, B, C, D, h0)
    assert rel(y1, y0) < 1e-10 and rel(H1, H0) < 1e-10


@pytest.mark.parametrize("chunk", [1, 2, 5, 8, 23, 100])           # divisors, non-divisors, whole sequence, longer than l
@pytest.mark.parametrize("with_h0", [False, True])
def test_chunked_equals_recurrent(chunk, with_h0):
    x, dt, A, B, C, D = inputs()
    h0 = torch.randn(2, 3, 5, 4, dtype=F64) if with_h0 else None
    y0, H0 = ssd_recurrent(x, dt, A, B, C, D, h0)
    y1, H1 = ssd_chunked(x, dt, A, B, C, D, h0, chunk=chunk)
    assert rel(y1, y0) < 1e-10 and rel(H1, H0) < 1e-10


def test_decay_mask_is_one_semiseparable():
    """Every block strictly below the diagonal of M has rank 1, and M is lower triangular with unit diagonal."""
    S = torch.cumsum(-torch.rand(12, dtype=F64), 0)
    M = _segment_mask(S)
    assert torch.equal(torch.triu(M, 1), torch.zeros_like(M)) and torch.allclose(torch.diagonal(M), torch.ones(12, dtype=F64))
    for i in range(2, 10):
        assert torch.linalg.matrix_rank(M[i:, :i], tol=1e-10) == 1
    assert torch.linalg.matrix_rank(M) == 12                           # but M as a whole is full rank


def test_mask_entries_are_products_of_decays():
    a = torch.rand(6, dtype=F64) * 0.9 + 0.05
    M = _segment_mask(torch.cumsum(a.log(), 0))
    assert M[4, 1].item() == pytest.approx((a[2] * a[3] * a[4]).item(), rel=1e-12)   # a_{s+1} ... a_t with s=1, t=4


def test_long_sequence_with_fast_decay_stays_finite_and_accurate_in_fp32():
    x, dt, A, B, C, D = inputs(b=1, l=1024, h=2, p=2, n=3, dtype=torch.float32)
    dt = dt * 20                                                       # decay exp(dt A) tiny: cumulative log decay reaches -1e4
    y64, _ = ssd_recurrent(*(t.double() for t in (x, dt, A, B, C, D)))
    y, _ = ssd_chunked(x, dt, A, B, C, D, chunk=64)
    assert torch.isfinite(y).all() and rel(y.double(), y64) < 1e-4
    y2, _ = ssd_quadratic(x[:, :256], dt[:, :256], A, B[:, :256], C[:, :256], D)
    assert torch.isfinite(y2).all() and rel(y2.double(), y64[:, :256]) < 1e-4


def test_gradients_flow_through_the_chunked_form():
    x, dt, A, B, C, D = (t.requires_grad_() for t in inputs(b=1, l=7, h=2, p=2, n=3))
    assert torch.autograd.gradcheck(lambda *a: ssd_chunked(*a, chunk=3), (x, dt, A, B, C, D))


def test_causality():
    x, dt, A, B, C, D = inputs()
    y0, _ = ssd_chunked(x, dt, A, B, C, D, chunk=4)
    x2 = x.clone()
    x2[:, 15:] += 1
    y1, _ = ssd_chunked(x2, dt, A, B, C, D, chunk=4)
    torch.testing.assert_close(y0[:, :15], y1[:, :15])
    assert (y0[:, 15:] - y1[:, 15:]).abs().max() > 1e-3
