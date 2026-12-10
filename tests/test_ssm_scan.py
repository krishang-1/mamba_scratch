"""Fast chunked scan against the sequential reference. Backends registered in SCANS (except "ref") share
these tests through the `backend` fixture; chunk-specific tests call selective_scan_fast directly."""
import pytest
import torch

from conftest import random_ssm_inputs
from mamba import MambaConfig, MambaLM
from mamba.ssm import SCANS
from mamba.ssm_ref import selective_scan_ref
from mamba.ssm_scan import selective_scan_fast

F64, F32 = torch.float64, torch.float32
NAMES = ("x", "delta", "A", "B", "C", "D", "h0")
TOL = {F64: 1e-10, F32: 1e-5}


@pytest.fixture(params=[k for k in SCANS if k not in ("ref", "kernel")])   # "kernel" is GPU-only: test_ssm_kernel.py
def backend(request):
    return SCANS[request.param]


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def run(fn, inputs, gy, gh, b_disc, device="cpu", **kw):
    """Outputs, and gradients of <gy,y> + <gh,h_last> w.r.t. all seven inputs (None if h0 absent)."""
    leaves = [None if t is None else t.detach().to(device).clone().requires_grad_() for t in inputs]
    gy, gh = gy.to(device), gh.to(device)
    y, h = fn(*leaves[:6], h0=leaves[6], b_disc=b_disc, **kw)
    ((y * gy).sum() + (h * gh).sum()).backward()
    return y.detach(), h.detach(), [None if t is None else t.grad for t in leaves]


def check_against_ref(fn, shape, dtype, b_disc, with_h0=True, device="cpu", tol=None, **kw):
    b, l, d, n = shape
    x, delta, A, B, C, D = random_ssm_inputs(b, l, d, n, dtype=dtype)
    h0 = torch.randn(b, d, n, dtype=dtype) if with_h0 else None
    gy, gh = torch.randn(b, l, d, dtype=dtype), torch.randn(b, d, n, dtype=dtype)
    inputs = (x, delta, A, B, C, D, h0)
    y0, h0_, g0 = run(selective_scan_ref, inputs, gy, gh, b_disc, device)
    y1, h1, g1 = run(fn, inputs, gy, gh, b_disc, device, **kw)
    tol = tol or TOL[dtype]
    assert rel(y1, y0) < tol, "y"
    assert rel(h1, h0_) < tol, "final state"
    for name, a, r in zip(NAMES, g1, g0):
        if r is None:
            assert a is None
        else:
            assert rel(a, r) < tol, f"grad {name}: {rel(a, r):.2e}"


SHAPES = [(1, 1, 1, 1), (2, 1, 3, 4), (2, 7, 3, 4), (1, 64, 2, 3), (2, 65, 3, 4), (3, 130, 2, 16), (1, 200, 5, 1)]


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
@pytest.mark.parametrize("dtype", [F64, F32])
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_reference(backend, shape, dtype, b_disc):
    check_against_ref(backend, shape, dtype, b_disc)


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_without_initial_state(backend, b_disc):
    check_against_ref(backend, (2, 50, 3, 4), F64, b_disc, with_h0=False)


@pytest.mark.parametrize("chunk", [1, 2, 3, 7, 16, 64, 1000])
@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_chunk_size_does_not_change_results(chunk, b_disc):
    check_against_ref(selective_scan_fast, (2, 50, 3, 4), F64, b_disc, chunk=chunk)


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_gradcheck(b_disc):
    args = random_ssm_inputs(b=2, l=5, d=2, n=3)
    h0 = torch.randn(2, 2, 3, dtype=F64)
    inputs = tuple(t.requires_grad_() for t in (*args, h0))
    assert torch.autograd.gradcheck(lambda *a: selective_scan_fast(*a, b_disc=b_disc, chunk=2), inputs)


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_carried_state_matches_whole_sequence(b_disc):
    x, delta, A, B, C, D = random_ssm_inputs(l=37)
    full, h_full = selective_scan_fast(x, delta, A, B, C, D, b_disc=b_disc, chunk=8)
    cut = 13
    y1, h = selective_scan_fast(x[:, :cut], delta[:, :cut], A, B[:, :cut], C[:, :cut], D, b_disc=b_disc, chunk=8)
    y2, h = selective_scan_fast(x[:, cut:], delta[:, cut:], A, B[:, cut:], C[:, cut:], D, h0=h, b_disc=b_disc, chunk=8)
    torch.testing.assert_close(torch.cat([y1, y2], 1), full, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(h, h_full, rtol=1e-11, atol=1e-12)


def test_inputs_that_need_no_gradient():
    x, delta, A, B, C, D = random_ssm_inputs()
    delta.requires_grad_()
    y, _ = selective_scan_fast(x, delta, A, B, C, D)
    y.sum().backward()
    assert delta.grad is not None and x.grad is None and A.grad is None
    with torch.no_grad():
        y, _ = selective_scan_fast(x, delta, A, B, C, D)
    assert not y.requires_grad


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_half_precision_inputs_keep_an_fp32_state(b_disc):
    args = random_ssm_inputs(l=150, dtype=F32)
    half = [a.half().requires_grad_() for a in args]
    y, h = selective_scan_fast(*half, b_disc=b_disc)
    assert y.dtype == torch.float16 and h.dtype == F32
    exact = [a.detach().double().requires_grad_() for a in half]   # same rounded inputs, fp64 reference
    y0, h0_ = selective_scan_ref(*exact, b_disc=b_disc)
    assert rel(y.double(), y0) < 1e-3 and rel(h.double(), h0_) < 1e-5
    gy = torch.randn_like(y0)
    (y.float() * gy.float()).sum().backward()
    (y0 * gy).sum().backward()
    for name, a, e in zip(NAMES, half, exact):
        assert a.grad.dtype == torch.float16 and torch.isfinite(a.grad).all()
        assert rel(a.grad.double(), e.grad) < 3e-3, f"grad {name}: {rel(a.grad.double(), e.grad):.1e}"  # measured ~3e-4


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_fp16_x_with_fp32_delta_and_params_as_in_the_model(b_disc):
    """Under autocast the model passes fp16 x but fp32 delta, A, B, C, D, and an fp32 h0."""
    x, delta, A, B, C, D = random_ssm_inputs(b=2, l=100, d=3, n=4, dtype=F32)
    x = x.half()
    h0 = torch.randn(2, 3, 4)
    res = []
    for fn in (selective_scan_ref, selective_scan_fast):
        ins = [t.clone().requires_grad_() for t in (x, delta, A, B, C, D, h0)]
        y, h = fn(*ins[:6], h0=ins[6], b_disc=b_disc)
        (y.float().pow(2).sum() + h.sum()).backward()
        res.append((y, h, [t.grad for t in ins]))
    assert res[1][0].dtype == torch.float16 and res[1][1].dtype == F32
    assert rel(res[1][0].float(), res[0][0].float()) < 1e-3 and rel(res[1][1], res[0][1]) < 1e-5
    for name, a, r in zip(NAMES, res[1][2], res[0][2]):
        assert a.dtype == r.dtype, name
        assert rel(a.float(), r.float()) < 5e-3, name


def test_h0_dtype_may_differ_from_x():
    x, delta, A, B, C, D = random_ssm_inputs(l=20, dtype=F32)
    h0 = torch.randn(2, 3, 4, dtype=F64, requires_grad=True)
    y, h = selective_scan_fast(x, delta, A, B, C, D, h0=h0)
    (y.sum() + h.sum()).backward()
    assert h0.grad.dtype == F64 and torch.isfinite(h0.grad).all()


def test_non_contiguous_inputs():
    x, delta, A, B, C, D = random_ssm_inputs(b=2, l=30, d=4, n=3, dtype=F32)
    nc = [x.transpose(1, 2).contiguous().transpose(1, 2), delta.transpose(1, 2).contiguous().transpose(1, 2), A,
          B[:, :1].expand(-1, 30, -1), C.transpose(0, 1).contiguous().transpose(0, 1), D]
    assert not nc[0].is_contiguous() and not nc[3].is_contiguous()
    y0, _ = selective_scan_ref(*nc)
    y1, _ = selective_scan_fast(*nc, chunk=8)
    assert rel(y1, y0) < 1e-5


@pytest.mark.parametrize("subset", [(0,), (1,), (2,), (3,), (4,), (5,), (6,), (0, 3, 6), (1, 2, 4, 5)])
def test_any_subset_of_inputs_may_need_gradients(subset):
    x, delta, A, B, C, D = random_ssm_inputs(l=20)
    h0 = torch.randn(2, 3, 4, dtype=F64)
    res = []
    for fn in (selective_scan_ref, selective_scan_fast):
        ins = [t.clone().requires_grad_(i in subset) for i, t in enumerate((x, delta, A, B, C, D, h0))]
        y, h = fn(*ins[:6], h0=ins[6])
        (y.pow(2).sum() + h.sum()).backward()
        res.append([t.grad for t in ins])
    for i, (a, r) in enumerate(zip(*[res[1], res[0]])):
        assert (a is None) == (i not in subset)
        if a is not None:
            assert rel(a, r) < 1e-10, NAMES[i]


def test_double_backward_raises_instead_of_returning_wrong_numbers():
    x, delta, A, B, C, D = random_ssm_inputs(l=10)
    delta.requires_grad_()
    y, _ = selective_scan_fast(x, delta, A, B, C, D, chunk=3)
    (g,) = torch.autograd.grad((y**2).sum(), delta, create_graph=True)
    with pytest.raises(RuntimeError):
        torch.autograd.grad(g.sum(), delta)


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
@pytest.mark.parametrize("scale", [1e-6, 1e-3, 3.0, 50.0])
def test_extreme_delta_against_fp64_reference(scale, b_disc):
    """delta*A from ~1e-6 to ~ -1000: exp underflows to 0 (fine), nothing may overflow or turn NaN."""
    x, delta, A, B, C, D = random_ssm_inputs(b=1, l=300, d=3, n=4)
    delta = delta / delta.mean() * scale
    y0, h0_, g0 = run(selective_scan_ref, (x, delta, A, B, C, D, None), torch.ones(1, 300, 3, dtype=F64),
                      torch.ones(1, 3, 4, dtype=F64), b_disc)
    cast = [t.float() for t in (x, delta, A, B, C, D)]
    y1, h1, g1 = run(selective_scan_fast, (*cast, None), torch.ones(1, 300, 3), torch.ones(1, 3, 4), b_disc)
    assert torch.isfinite(y1).all() and rel(y1.double(), y0) < 1e-4 and rel(h1.double(), h0_) < 1e-4
    for name, a, r in zip(NAMES, g1, g0):
        if r is not None:
            assert torch.isfinite(a).all() and rel(a.double(), r) < 1e-3, f"grad {name}"


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_long_sequence_with_many_chunks(b_disc):
    check_against_ref(selective_scan_fast, (1, 2048, 2, 4), F64, b_disc, with_h0=True)


@pytest.mark.slow
def test_length_8192():
    x, delta, A, B, C, D = random_ssm_inputs(b=1, l=8192, d=2, n=4)
    y0, h0_ = selective_scan_ref(x, delta, A, B, C, D)
    y1, h1 = selective_scan_fast(x, delta, A, B, C, D)
    assert rel(y1, y0) < 1e-10 and rel(h1, h0_) < 1e-10


@pytest.mark.parametrize("dtype", [F64, F32])
def test_phi_is_accurate_elementwise(dtype):
    """Elementwise (not norm-wise): near z=0 the direct form is all rounding noise, and phi(0)=1/2."""
    from mamba.ssm_scan import _phi
    z = -torch.logspace(-8, 2, 600, dtype=F64)
    exact = torch.where(z.abs() > 1e-3, (z * torch.exp(z) - torch.expm1(z)) / z**2,
                        0.5 + z / 3 + z**2 / 8 + z**3 / 30)   # series is exact to ~1e-13 below 1e-3
    got = _phi(z.to(dtype)).double()
    assert ((got - exact).abs() / exact).max() < (1e-5 if dtype == F32 else 1e-12)
    z = -torch.linspace(0.19, 0.21, 21, dtype=F64)           # no jump where the two forms meet
    assert rel(_phi(z), (z * torch.exp(z) - torch.expm1(z)) / z**2) < 1e-13


def test_mamba_lm_matches_reference():
    ids = torch.randint(32, (2, 150))   # three chunks at the default size
    for b_disc in ("euler", "zoh"):
        ref = MambaLM(MambaConfig.tiny(scan="ref", b_disc=b_disc))
        fast = MambaLM(MambaConfig.tiny(scan="fast", b_disc=b_disc))
        fast.load_state_dict(ref.state_dict())
        out = []
        for m in (ref, fast):
            logits = m(ids)
            logits.pow(2).mean().backward()
            out.append((logits, {k: p.grad for k, p in m.named_parameters()}))
        assert rel(out[1][0], out[0][0]) < 1e-5
        for k, g in out[0][1].items():
            assert rel(out[1][1][k], g) < 1e-4, k


def test_recurrent_step_still_matches_fast_forward():
    model = MambaLM(MambaConfig.tiny(scan="fast"))
    ids = torch.randint(32, (1, 12))
    full = model(ids)
    state = model.init_state(1)
    steps = []
    for t in range(12):
        logits, state = model.step(ids[:, t], state)
        steps.append(logits)
    assert rel(torch.stack(steps, 1), full) < 1e-5


def saved_bytes(fn, args):
    sizes = []

    def pack(t):
        sizes.append(t.untyped_storage().nbytes())   # storage, so a small view of a big tensor counts as big
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        fn(*args)
    return sum(sizes), max(sizes)


def test_saved_memory_does_not_grow_like_l_d_n():
    """Backward may keep inputs and chunk-boundary states, never the (b,l,d,n) states."""
    b, l, d, n = 2, 512, 32, 16
    args = [t.float().requires_grad_() for t in random_ssm_inputs(b, l, d, n)]
    full_state = b * l * d * n * 4
    total, biggest = saved_bytes(selective_scan_fast, args)
    assert biggest < full_state / 8 and total < full_state / 4
    ref_total, _ = saved_bytes(selective_scan_ref, args)
    assert ref_total > full_state                      # the check can tell the two apart


def test_chunk_boundary_states_do_not_pin_whole_chunks():
    """h = hs[:, -1] without .clone() is a view that keeps every (b,K,d,n) chunk alive until the loop ends."""
    from mamba.ssm_scan import _forward_chunks
    b, l, d, n, K = 1, 256, 8, 16, 16
    x, delta, A, B, C, D = random_ssm_inputs(b, l, d, n, dtype=F32)
    y, h, bounds = _forward_chunks(x, delta, A, B, C, D, None, "euler", K)
    assert bounds.shape == (b, l // K, d, n)
    assert h.untyped_storage().nbytes() == h.numel() * h.element_size()
    assert bounds.untyped_storage().nbytes() == bounds.numel() * bounds.element_size()
    # and the clone must not be what breaks values: state at each boundary equals the reference's
    for c in range(1, l // K):
        _, h_ref = selective_scan_ref(x[:, :c * K], delta[:, :c * K], A, B[:, :c * K], C[:, :c * K], D)
        assert rel(bounds[:, c], h_ref) < 1e-5
