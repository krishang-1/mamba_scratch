"""SSD Triton kernel (mamba/ssd_triton.py) against mamba/ssd.py's ssd_scan. GPU tests skip without CUDA and Triton.

Tolerances, fixed before the first GPU run (notes/SSD_KERNEL_PLAN.md section 5) and not to be loosened:
  fp32 kernel against ssd_scan in fp64 on the same inputs (relative norm error): y and final state 1e-5 at ordinary decay, 1e-4 at fast decay
  (dt x 20, l = 1000); every gradient 1e-4. These are tests/test_ssd.py's fp32 bounds for ssd_scan itself. Error analysis: each output is a sum of
  at most Q + nc terms with factors exp(.) <= 1, so fp32 rounding is of order (Q + nc) x 6e-8 relative; gradients add a reverse cumsum over Q
  terms and, for dA and dD, sums over b x l.
  fp64 kernel against ssd_scan in fp64: 1e-10 for outputs and gradients; gradcheck at a tiny shape.
"""
import pytest
import torch

from mamba.ssd import SSD_SCANS, ssd_scan
from mamba.ssd_triton import HAVE_TRITON, ssd_scan_triton
from test_ssd_ref import inputs, rel

F32, F64 = torch.float32, torch.float64
NAMES = ["x", "dt", "A", "B", "C", "D", "h0"]
TOL_Y, TOL_Y_FAST, TOL_G, TOL_64 = 1e-5, 1e-4, 1e-4, 1e-10
needs_gpu = pytest.mark.skipif(not (torch.cuda.is_available() and HAVE_TRITON), reason="needs CUDA and Triton")
gpu = [pytest.mark.gpu, needs_gpu]

# (b, l, h, p, n, chunk): divisible, l not a multiple of Q with p and n padded, a single step, l < Q, full 64-wide tiles, Q = 128, many chunks
SHAPES = [(2, 64, 2, 16, 16, 16), (2, 100, 3, 8, 5, 32), (1, 1, 1, 1, 1, 16), (2, 37, 2, 4, 3, 64), (2, 257, 4, 64, 64, 64),
          (1, 300, 2, 32, 16, 128), (2, 129, 3, 24, 48, 16)]


def err(a, r):
    """Relative norm error of a gradient. Where the fp64 reference is exactly zero everywhere (bug B19: dA at l = 1 without h0, both 0, and 0/0 was
    nan), the kernel's gradient must be exactly zero too: the error is then 0, otherwise inf. No tolerance changes."""
    if r.abs().max() == 0:
        return 0.0 if (a == 0).all() else float("inf")
    return rel(a, r)


def make(b, l, h, p, n, dt_scale=1.0, seed=0):
    torch.manual_seed(seed)
    x, dt, A, B, C, D = inputs(b, l, h, p, n)
    return [x, dt * dt_scale, A, B, C, D], torch.randn(b, h, n, p, dtype=F64)


def run(fn, base, h0, gy, gH, dtype, device="cuda", **kw):
    """y, final state and the 7 gradients (None where the input has none), every input cast to dtype on device."""
    ins = [t.to(device, dtype).requires_grad_() for t in base] + [None if h0 is None else h0.to(device, dtype).requires_grad_()]
    y, H = fn(*ins, **kw)
    outs, grads_in = [y], [gy.to(device, dtype)]
    if gH is not None:
        outs.append(H)
        grads_in.append(gH.to(device, dtype))
    torch.autograd.backward(outs, grads_in)
    return y.detach(), H.detach(), [None if t is None else t.grad for t in ins]


def compare(shape, with_h0, final_grad, dt_scale=1.0, tol_y=TOL_Y):
    b, l, h, p, n, chunk = shape
    base, h0 = make(b, l, h, p, n, dt_scale)
    h0 = h0 if with_h0 else None
    gy = torch.randn(b, l, h, p, dtype=F64)
    gH = torch.randn(b, h, n, p, dtype=F64) if final_grad else None
    y0, H0, g0 = run(ssd_scan, base, h0, gy, gH, F64, chunk=chunk)
    y1, H1, g1 = run(ssd_scan_triton, base, h0, gy, gH, F32, chunk=chunk)
    assert y1.dtype == F32 and H1.dtype == F32 and y1.shape == y0.shape and H1.shape == H0.shape
    assert torch.isfinite(y1).all() and torch.isfinite(H1).all()
    assert rel(y1.double(), y0) < tol_y, f"y {rel(y1.double(), y0):.2e}"
    assert rel(H1.double(), H0) < tol_y, f"H {rel(H1.double(), H0):.2e}"
    for name, a, r in zip(NAMES, g1, g0):
        if r is None:
            assert a is None, name
            continue
        assert a.dtype == F32 and torch.isfinite(a).all(), name
        assert err(a.double(), r) < TOL_G, f"{name}: {err(a.double(), r):.2e}"


def test_registered_and_clear_error_without_a_gpu():
    assert SSD_SCANS["kernel"] is ssd_scan_triton and SSD_SCANS["torch"] is ssd_scan
    if torch.cuda.is_available() and HAVE_TRITON:
        pytest.skip("this machine has a GPU; the error path is for CPU tensors")
    base, _ = make(1, 8, 1, 2, 2)
    with pytest.raises(RuntimeError, match="CUDA|triton"):
        ssd_scan_triton(*(t.float() for t in base))


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("final_grad", [True, False])
@pytest.mark.parametrize("with_h0", [True, False])
@pytest.mark.parametrize("shape", SHAPES)
def test_fp32_matches_fp64_ssd_scan(shape, with_h0, final_grad):
    compare(shape, with_h0, final_grad)


@pytest.mark.gpu
@needs_gpu
def test_fast_decay_long_sequence():
    """dt x 20 at l = 1000: cumulative log decay about -1e4; every exponent stays <= 0, so the kernel must stay finite and accurate."""
    compare((1, 1000, 2, 16, 16, 64), True, True, dt_scale=20.0, tol_y=TOL_Y_FAST)


@pytest.mark.gpu
@needs_gpu
def test_chunk_size_does_not_change_results():
    base, h0 = make(2, 300, 2, 16, 8)
    gy, gH = torch.randn(2, 300, 2, 16, dtype=F64), torch.randn(2, 2, 8, 16, dtype=F64)
    res = [run(ssd_scan_triton, base, h0, gy, gH, F32, chunk=q) for q in (16, 32, 64, 128)]
    y0, H0, g0 = res[0]
    for y, H, g in res[1:]:
        assert rel(y, y0) < TOL_Y and rel(H, H0) < TOL_Y
        for name, a, r in zip(NAMES, g, g0):
            assert err(a, r) < TOL_G, name


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("shape", [(2, 23, 3, 4, 5, 16), (1, 40, 2, 3, 2, 16), (2, 17, 1, 16, 16, 32)])
def test_fp64_kernel_equals_fp64_ssd_scan(shape):
    b, l, h, p, n, chunk = shape
    base, h0 = make(b, l, h, p, n)
    gy, gH = torch.randn(b, l, h, p, dtype=F64), torch.randn(b, h, n, p, dtype=F64)
    y0, H0, g0 = run(ssd_scan, base, h0, gy, gH, F64, chunk=chunk)
    y1, H1, g1 = run(ssd_scan_triton, base, h0, gy, gH, F64, chunk=chunk)
    assert y1.dtype == F64 and rel(y1, y0) < TOL_64 and rel(H1, H0) < TOL_64
    for name, a, r in zip(NAMES, g1, g0):
        assert err(a, r) < TOL_64, f"{name}: {err(a, r):.2e}"


@pytest.mark.gpu
@needs_gpu
def test_gradcheck_fp64():
    base, h0 = make(1, 20, 2, 4, 3)
    ins = [t.cuda().requires_grad_() for t in (*base, h0)]
    assert torch.autograd.gradcheck(lambda *a: ssd_scan_triton(*a, chunk=16), ins)


@pytest.mark.gpu
@needs_gpu
def test_two_runs_are_bit_identical():
    """No atomics: dB and dC are per-head partials summed by torch, so every output and gradient repeats exactly."""
    base, h0 = make(2, 200, 4, 32, 16)
    gy, gH = torch.randn(2, 200, 4, 32, dtype=F64), torch.randn(2, 4, 16, 32, dtype=F64)
    r0 = run(ssd_scan_triton, base, h0, gy, gH, F32)
    r1 = run(ssd_scan_triton, base, h0, gy, gH, F32)
    assert torch.equal(r0[0], r1[0]) and torch.equal(r0[1], r1[1])
    for name, a, b in zip(NAMES, r0[2], r1[2]):
        assert torch.equal(a, b), name


@pytest.mark.gpu
@needs_gpu
def test_gradients_only_for_inputs_that_need_them():
    base, _ = make(1, 40, 2, 8, 4)
    x, dt, A, B, C, D = (t.float().cuda() for t in base)
    dt.requires_grad_()
    y, _ = ssd_scan_triton(x, dt, A, B, C, D)
    y.sum().backward()
    assert dt.grad is not None and x.grad is None and B.grad is None


@pytest.mark.gpu
@needs_gpu
def test_non_contiguous_inputs():
    base, _ = make(2, 50, 3, 8, 4)
    x, dt, A, B, C, D = (t.float().cuda() for t in base)
    nc = [x.transpose(1, 2).contiguous().transpose(1, 2), dt.transpose(1, 2).contiguous().transpose(1, 2), A,
          B[:, :1].expand(-1, 50, -1), C.transpose(0, 1).contiguous().transpose(0, 1), D]
    y0, H0 = ssd_scan(*(t.double() for t in nc), chunk=16)
    y1, H1 = ssd_scan_triton(*nc, chunk=16)
    assert rel(y1.double(), y0) < TOL_Y and rel(H1.double(), H0) < TOL_Y


@pytest.mark.gpu
@needs_gpu
def test_bad_arguments():
    base, _ = make(1, 20, 2, 4, 3)
    x, dt, A, B, C, D = (t.float().cuda() for t in base)
    for q in (8, 48, 0):
        with pytest.raises(ValueError):
            ssd_scan_triton(x, dt, A, B, C, D, chunk=q)
    with pytest.raises(ValueError):
        ssd_scan_triton(x.half(), dt, A, B, C, D)
    big = torch.zeros(1, 4, 1, 129, device="cuda")
    with pytest.raises(ValueError):
        ssd_scan_triton(big, dt[:, :4, :1], A[:1], B[:, :4], C[:, :4], D[:1])
