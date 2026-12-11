"""Triton kernel against the reference. GPU tests are skipped without CUDA + Triton; run them on a T4 (kaggle/job_b)."""
import pytest
import torch

from conftest import random_ssm_inputs
from mamba import MambaConfig, MambaLM
from mamba.ssm import SCANS
from mamba.ssm_ref import selective_scan_ref
from mamba.ssm_triton import HAVE_TRITON, selective_scan_triton
from test_ssm_scan import NAMES, check_against_ref, rel, run

F32 = torch.float32
needs_gpu = pytest.mark.skipif(not (torch.cuda.is_available() and HAVE_TRITON), reason="needs CUDA and Triton")


def test_registered_and_clear_error_without_a_gpu():
    assert SCANS["kernel"] is selective_scan_triton
    x, delta, A, B, C, D = random_ssm_inputs(dtype=F32)
    if torch.cuda.is_available() and HAVE_TRITON:
        pytest.skip("this machine has a GPU; the error path is for CPU tensors")
    with pytest.raises(RuntimeError, match="CUDA|triton"):
        selective_scan_triton(x, delta, A, B, C, D)


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
@pytest.mark.parametrize("n", [1, 3, 4, 5, 12, 16, 24, 48, 64, 100, 128, 256])   # power-of-two and padded tiles, 1/2/4 warps
@pytest.mark.parametrize("l", [1, 7, 64, 65, 200])
def test_fp32_matches_reference(l, n, b_disc):
    check_against_ref(selective_scan_triton, (2, l, 24, n), F32, b_disc, device="cuda", tol=1e-5)


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
@pytest.mark.parametrize("chunk", [1, 5, 16])
def test_chunk_sizes_and_no_h0(chunk, b_disc):
    check_against_ref(selective_scan_triton, (2, 70, 20, 4), F32, b_disc, with_h0=False, device="cuda", tol=1e-5, chunk=chunk)


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
@pytest.mark.parametrize("n", [1, 4, 16, 64])
def test_fp16_inputs_fp32_state(n, b_disc):
    """Same rounded fp16 inputs to both; the reference keeps an fp32 state too. Output and grads to 1e-3."""
    b, l, d = 2, 130, 24
    args = [t.half() for t in random_ssm_inputs(b, l, d, n, dtype=F32)]
    inputs = (*args, torch.randn(b, d, n))
    gy, gh = torch.randn(b, l, d).half(), torch.randn(b, d, n)
    y0, h0_, g0 = run(selective_scan_ref, inputs, gy, gh, b_disc, "cuda")
    y1, h1, g1 = run(selective_scan_triton, inputs, gy, gh, b_disc, "cuda")
    assert y1.dtype == torch.float16 and h1.dtype == F32
    assert rel(y1.float(), y0.float()) < 1e-3 and rel(h1, h0_) < 1e-3
    for name, a, r in zip(NAMES, g1, g0):
        assert a.dtype == r.dtype and torch.isfinite(a).all(), name
        assert rel(a.float(), r.float()) < 1e-3, f"{name}: {rel(a.float(), r.float()):.2e}"


@pytest.mark.gpu
@needs_gpu
def test_run_to_run_variation_is_confined_to_the_atomic_gradients():
    """dB and dC use atomic_add (order varies); everything else must be bit-identical between runs."""
    b, l, d, n = 2, 200, 64, 16
    inputs = tuple(t.float() for t in random_ssm_inputs(b, l, d, n)) + (None,)
    gy, gh = torch.randn(b, l, d), torch.zeros(b, d, n)
    runs = [run(selective_scan_triton, inputs, gy, gh, "zoh", "cuda") for _ in range(3)]
    for name, i in zip(NAMES, range(7)):
        a, r = runs[0][2][i], runs[1][2][i]
        if a is None:
            continue
        if name in ("B", "C"):
            assert rel(a, r) < 1e-6
        else:
            assert torch.equal(a, r), name
    assert torch.equal(runs[0][0], runs[1][0])


@pytest.mark.gpu
@needs_gpu
def test_gradients_only_for_inputs_that_need_them():
    x, delta, A, B, C, D = (t.float().cuda() for t in random_ssm_inputs(l=20, dtype=F32))
    delta.requires_grad_()
    y, _ = selective_scan_triton(x, delta, A, B, C, D)
    y.sum().backward()
    assert delta.grad is not None and x.grad is None


@pytest.mark.gpu
@needs_gpu
def test_mamba_lm_with_kernel_matches_reference():
    ids = torch.randint(32, (2, 150)).cuda()
    out = []
    ref = MambaLM(MambaConfig.tiny(scan="ref")).cuda()
    ker = MambaLM(MambaConfig.tiny(scan="kernel")).cuda()
    ker.load_state_dict(ref.state_dict())
    for m in (ref, ker):
        logits = m(ids)
        logits.pow(2).mean().backward()
        out.append((logits, {k: p.grad for k, p in m.named_parameters()}))
    assert rel(out[1][0], out[0][0]) < 1e-4
    for k, g in out[0][1].items():
        assert rel(out[1][1][k], g) < 1e-3, k


@pytest.mark.gpu
@needs_gpu
def test_longer_sequence_against_fp64_reference():
    """L=4096 fp32 kernel versus the reference run in fp64 on the same inputs (reference error is not the target)."""
    x, delta, A, B, C, D = random_ssm_inputs(b=1, l=4096, d=16, n=16)
    y0, h0_ = selective_scan_ref(x.cuda(), delta.cuda(), A.cuda(), B.cuda(), C.cuda(), D.cuda())
    y1, h1 = selective_scan_triton(*(t.float().cuda() for t in (x, delta, A, B, C, D)))
    assert rel(y1.double(), y0) < 1e-4 and rel(h1.double(), h0_) < 1e-4


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_fp16_x_with_fp32_delta_and_params_as_in_the_model(b_disc):
    """Under autocast the model passes fp16 x but fp32 delta, A, B, C, D, and an fp32 h0: dtypes of grads must follow."""
    x, delta, A, B, C, D = random_ssm_inputs(b=2, l=100, d=24, n=4, dtype=F32)
    inputs = (x.half(), delta, A, B, C, D, torch.randn(2, 24, 4))
    gy, gh = torch.randn(2, 100, 24).half(), torch.randn(2, 24, 4)
    y0, h0_, g0 = run(selective_scan_ref, inputs, gy, gh, b_disc, "cuda")
    y1, h1, g1 = run(selective_scan_triton, inputs, gy, gh, b_disc, "cuda")
    assert y1.dtype == torch.float16 and h1.dtype == F32
    assert rel(y1.float(), y0.float()) < 1e-3 and rel(h1, h0_) < 1e-4
    for name, a, r in zip(NAMES, g1, g0):
        assert a.dtype == r.dtype, f"{name}: {a.dtype} vs {r.dtype}"
        # fp32 inputs must get fp32-accurate gradients: autograd would silently re-cast a gradient that the kernel
        # rounded to fp16, so only a tight tolerance on the fp32 inputs can see that mistake
        assert rel(a.float(), r.float()) < (2e-3 if a.dtype == torch.float16 else 1e-4), name


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_many_programs_share_the_atomic_gradients(b_disc):
    """d=512 means 32 programs per batch element all adding into dB and dC; backward at length 1024."""
    check_against_ref(selective_scan_triton, (2, 1024, 512, 16), F32, b_disc, device="cuda", tol=1e-4)


@pytest.mark.gpu
@needs_gpu
@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
@pytest.mark.parametrize("scale", [1e-6, 1e-3, 3.0, 50.0])
def test_extreme_delta_against_fp64_reference(scale, b_disc):
    x, delta, A, B, C, D = random_ssm_inputs(b=1, l=300, d=20, n=4)
    delta = delta / delta.mean() * scale
    gy, gh = torch.ones(1, 300, 20, dtype=torch.float64), torch.ones(1, 20, 4, dtype=torch.float64)
    y0, h0_, g0 = run(selective_scan_ref, (x, delta, A, B, C, D, None), gy, gh, b_disc, "cuda")
    cast = tuple(t.float() for t in (x, delta, A, B, C, D))
    y1, h1, g1 = run(selective_scan_triton, (*cast, None), gy.float(), gh.float(), b_disc, "cuda")
    assert torch.isfinite(y1).all() and rel(y1.double(), y0) < 1e-4 and rel(h1.double(), h0_) < 1e-4
    for name, a, r in zip(NAMES, g1, g0):
        if r is not None:
            assert torch.isfinite(a).all() and rel(a.double(), r) < 1e-3, name


@pytest.mark.gpu
@needs_gpu
def test_non_contiguous_inputs():
    x, delta, A, B, C, D = (t.float() for t in random_ssm_inputs(b=2, l=30, d=24, n=4))
    nc = [x.transpose(1, 2).contiguous().transpose(1, 2), delta.transpose(1, 2).contiguous().transpose(1, 2), A,
          B[:, :1].expand(-1, 30, -1), C.transpose(0, 1).contiguous().transpose(0, 1), D]
    nc = [t.cuda().requires_grad_() if t.dtype.is_floating_point else t for t in nc]
    y0, _ = selective_scan_ref(*nc)
    y1, _ = selective_scan_triton(*nc, chunk=8)
    assert rel(y1, y0) < 1e-5
    y1.sum().backward()
    assert all(torch.isfinite(t.grad).all() for t in nc)


@pytest.mark.gpu
@needs_gpu
def test_other_cuda_device_than_current():
    if torch.cuda.device_count() < 2:
        pytest.skip("needs two GPUs")
    check_against_ref(selective_scan_triton, (2, 40, 24, 4), F32, "euler", device="cuda:1", tol=1e-5)


@pytest.mark.gpu
@needs_gpu
def test_size_guards_and_chunk_longer_than_l():
    x, delta, A, B, C, D = (t.float().cuda() for t in random_ssm_inputs(l=5))
    y0, _ = selective_scan_ref(x, delta, A, B, C, D)
    y1, _ = selective_scan_triton(x, delta, A, B, C, D, chunk=4096)
    assert rel(y1, y0) < 1e-5
    with pytest.raises(ValueError):
        selective_scan_triton(x[:, :0], delta[:, :0], A, B[:, :0], C[:, :0], D)
    with pytest.raises(ValueError):
        selective_scan_triton(x.double(), delta, A, B, C, D)


@pytest.mark.gpu
@needs_gpu
def test_gate_product_beyond_fp16_range_kernel_path():
    """Bug B14 on the T4 path: y * silu(z) ~ 1e5 under fp16 autocast with the Triton scan must stay finite and agree with fp32."""
    from test_block import big_gate_mixer
    mixer = big_gate_mixer("kernel").cuda()
    u = torch.randn(2, 32, mixer.in_proj.in_features, device="cuda")
    with torch.no_grad():
        full = mixer(u)
        with torch.autocast("cuda", dtype=torch.float16):
            y = mixer(u)
    assert torch.isfinite(full).all() and torch.isfinite(y).all()
    assert (y.float() - full).norm() / full.norm() < 1e-2
