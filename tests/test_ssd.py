"""mamba/ssd.py (vectorised chunked SSD) against the reference forms of mamba/ssd_ref.py, in fp64 and fp32, values and gradients."""
import pytest
import torch

from mamba.ssd import ssd_scan
from mamba.ssd_ref import ssd_chunked, ssd_quadratic, ssd_recurrent
from test_ssd_ref import inputs, rel

F64 = torch.float64


@pytest.mark.parametrize("chunk", [1, 3, 8, 23, 64])                 # divisor-free sizes, the whole sequence, longer than l
@pytest.mark.parametrize("with_h0", [False, True])
def test_fp64_equals_recurrent_and_quadratic(chunk, with_h0):
    x, dt, A, B, C, D = inputs()                                     # l = 23
    h0 = torch.randn(2, 3, 5, 4, dtype=F64) if with_h0 else None
    y, H = ssd_scan(x, dt, A, B, C, D, h0, chunk=chunk)
    for form in (ssd_recurrent, ssd_quadratic):
        y0, H0 = form(x, dt, A, B, C, D, h0)
        assert rel(y, y0) < 1e-11 and rel(H, H0) < 1e-11, form.__name__
    y1, H1 = ssd_chunked(x, dt, A, B, C, D, h0, chunk=chunk)
    assert rel(y, y1) < 1e-11 and rel(H, H1) < 1e-11


def test_fp32_against_fp64_reference_long_sequence_with_fast_decay():
    """Error analysis: each output is a sum of up to Q + 1 terms with factors exp(S_t - S_s) <= 1, so fp32 rounding gives a relative error of order
    Q x 6e-8 per chunk plus the carried state; 1e-4 (as in test_ssd_ref for fp32) leaves a wide margin and was not tuned to pass."""
    x, dt, A, B, C, D = inputs(b=1, l=1000, h=2, p=2, n=3, dtype=torch.float32)
    dt = dt * 20                                                     # cumulative log decay reaches about -1e4: exp(-S) alone would overflow
    y64, H64 = ssd_recurrent(*(t.double() for t in (x, dt, A, B, C, D)))
    y, H = ssd_scan(x, dt, A, B, C, D, chunk=64)
    assert y.dtype == torch.float32 and torch.isfinite(y).all()
    assert rel(y.double(), y64) < 1e-4 and rel(H.double(), H64) < 1e-4


def test_fp32_ordinary_decay_matches_fp64():
    x, dt, A, B, C, D = inputs(b=2, l=200, dtype=torch.float32)
    h0 = torch.randn(2, 3, 5, 4)
    y64, H64 = ssd_quadratic(*(t.double() for t in (x, dt, A, B, C, D)), h0.double())
    y, H = ssd_scan(x, dt, A, B, C, D, h0, chunk=32)
    assert rel(y.double(), y64) < 1e-5 and rel(H.double(), H64) < 1e-5


def test_gradcheck_fp64():
    x, dt, A, B, C, D = (t.requires_grad_() for t in inputs(b=1, l=7, h=2, p=2, n=3))
    h0 = torch.randn(1, 2, 3, 2, dtype=F64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda *a: ssd_scan(*a, chunk=3), (x, dt, A, B, C, D, h0))


@pytest.mark.parametrize("dtype,tol", [(F64, 1e-10), (torch.float32, 1e-4)])
def test_gradients_equal_the_recurrent_forms(dtype, tol):
    """Gradients of all inputs and h0 through ssd_scan against autograd through ssd_recurrent in fp64 (the fp32 case is judged against fp64)."""
    base = inputs(b=2, l=37, dtype=F64)
    h0 = torch.randn(2, 3, 5, 4, dtype=F64)
    gy, gH = torch.randn(2, 37, 3, 4, dtype=F64), torch.randn(2, 3, 5, 4, dtype=F64)

    def grads(fn, dt_, **kw):
        ins = [t.to(dt_).clone().requires_grad_() for t in (*base, h0)]
        y, H = fn(*ins, **kw)
        torch.autograd.backward([y, H], [gy.to(y.dtype), gH.to(H.dtype)])
        return [t.grad.double() for t in ins]

    ref = grads(ssd_recurrent, F64)
    for name, g, r in zip(["x", "dt", "A", "B", "C", "D", "h0"], grads(ssd_scan, dtype, chunk=8), ref):
        assert rel(g, r) < tol, name


def test_dtype_and_shape_and_bad_chunk():
    x, dt, A, B, C, D = inputs(dtype=torch.float32)
    y, H = ssd_scan(x.half(), dt, A, B, C, D, chunk=4)
    assert y.dtype == torch.float16 and H.dtype == torch.float32 and y.shape == x.shape and H.shape == (2, 3, 5, 4)
    with pytest.raises(ValueError):
        ssd_scan(x, dt, A, B, C, D, chunk=0)
