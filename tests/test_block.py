import dataclasses
import math

import pytest
import torch
import torch.nn.functional as F
from torch.func import functional_call

from mamba import MambaConfig, MambaMixer, ResidualBlock, RMSNorm, SelectiveSSM

TINY = MambaConfig.tiny()


@pytest.mark.parametrize("overrides", [
    {}, {"b_disc": "zoh"}, {"d_conv": 1}, {"d_state": 1}, {"expand": 1}, {"dt_rank": 3},
])
@pytest.mark.parametrize("b, l", [(1, 1), (2, 9)])
def test_shapes(overrides, b, l):
    cfg = MambaConfig.tiny(**overrides)
    u = torch.randn(b, l, cfg.d_model)
    assert MambaMixer(cfg)(u).shape == u.shape


def test_A_init_is_s4d_real():
    ssm = SelectiveSSM(TINY)
    expected = -torch.arange(1.0, TINY.d_state + 1).expand(TINY.d_inner, -1)
    torch.testing.assert_close(-torch.exp(ssm.A_log), expected)


def test_delta_init_is_log_uniform():
    cfg = MambaConfig.tiny(d_model=4096, dt_rank=1)
    dt = F.softplus(SelectiveSSM(cfg).dt_proj.bias.detach().double())
    assert dt.min() >= cfg.dt_min * (1 - 1e-4) and dt.max() <= cfg.dt_max * (1 + 1e-4)
    # Kolmogorov-Smirnov distance between log(dt) and the uniform CDF; 1.63/sqrt(n) is p = 0.01.
    u = ((dt.log() - math.log(cfg.dt_min)) / math.log(cfg.dt_max / cfg.dt_min)).sort().values
    n = len(u)
    ks = (u - (torch.arange(n) + 0.5) / n).abs().max() + 0.5 / n
    assert ks < 1.63 / math.sqrt(n)


def test_ssm_parameters_depend_on_the_input():
    ssm = SelectiveSSM(TINY)
    delta, A, B, C, _ = ssm.ssm_params(torch.randn(1, 2, TINY.d_inner))
    assert (delta > 0).all() and (A < 0).all()
    for p in (delta, B, C):
        assert not torch.allclose(p[:, 0], p[:, 1])


@pytest.mark.parametrize("t", [0, 4, 8])
def test_causality(t):
    """Changing token t leaves outputs before t bit-identical, and does change t onwards."""
    block = ResidualBlock(TINY)
    u = torch.randn(2, 9, TINY.d_model)
    v = u.clone()
    v[:, t] += 1.0
    a, b = block(u), block(v)
    assert torch.equal(a[:, :t], b[:, :t])
    assert ((a[:, t:] - b[:, t:]).abs().amax(dim=(0, 2)) > 0).all()


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_gradcheck_input_and_every_parameter(b_disc):
    cfg = MambaConfig.tiny(d_model=2, d_state=2, d_conv=3, b_disc=b_disc)
    block = ResidualBlock(cfg).double()
    names, params = zip(*block.named_parameters())
    u = torch.randn(1, 4, 2, dtype=torch.float64, requires_grad=True)

    def f(u, *params):
        return functional_call(block, dict(zip(names, params)), (u,))

    assert torch.autograd.gradcheck(f, (u, *params))


@pytest.mark.parametrize("overrides", [{}, {"b_disc": "zoh"}, {"d_conv": 1}])
def test_step_matches_forward(overrides):
    cfg = MambaConfig.tiny(**overrides)
    mixer = MambaMixer(cfg).double()
    u = torch.randn(2, 10, cfg.d_model, dtype=torch.float64)
    state, ys = mixer.init_state(2), []
    for t in range(10):
        y, state = mixer.step(u[:, t], state)
        ys.append(y)
    torch.testing.assert_close(torch.stack(ys, 1), mixer(u), rtol=1e-11, atol=1e-13)


def test_fp16_autocast_keeps_delta_and_state_in_fp32():
    mixer = MambaMixer(dataclasses.replace(TINY, d_state=16))
    u = torch.randn(2, 64, TINY.d_model)
    full = mixer(u)
    with torch.autocast("cpu", dtype=torch.float16):
        y = mixer(u)
        delta, *_ = mixer.ssm.ssm_params(torch.randn(1, 1, TINY.d_inner).half())
        _, state = mixer.step(u[:, 0], mixer.init_state(2))
    assert y.dtype == torch.float32          # the gate product and out_proj run in fp32 since B14 (it was fp16 before)
    assert delta.dtype == state.h.dtype == torch.float32
    assert (y.float() - full).norm() / full.norm() < 1e-2


def test_rmsnorm():
    x = 1000 * torch.randn(4, 5, 64)
    y = RMSNorm(64)(x)
    torch.testing.assert_close(y.pow(2).mean(-1), torch.ones(4, 5))
    # x^2 overflows fp16; done in fp16, rsqrt(inf) = 0 would silently return zeros.
    torch.testing.assert_close(RMSNorm(64)(x.half()).float(), y, rtol=2e-3, atol=2e-3)


def big_gate_mixer(scan="fast", D=2e4):
    """A mixer whose pre-out_proj product y * silu(z) is about 1e5 in places: D = 2e4 makes y ~ 2e4 * x, and the z half of in_proj is scaled so silu(z) ~ 5.
    Both y and silu(z) are inside fp16's range (65504); their product is not."""
    torch.manual_seed(3)
    mixer = MambaMixer(dataclasses.replace(TINY, d_state=4, scan=scan))
    with torch.no_grad():
        mixer.ssm.D.fill_(D)
        mixer.in_proj.weight[mixer.d_inner:] *= 8.0
    return mixer


def test_gate_product_beyond_fp16_range_stays_finite_under_autocast():
    """Bug B14: y * silu(z) overflowed fp16 (one element at 66,818 in a trained E1 model), made the whole token inf, then the loss NaN."""
    mixer = big_gate_mixer()
    u = torch.randn(2, 32, TINY.d_model)
    with torch.no_grad():
        full = mixer(u)
        x, z = mixer.in_proj(u).chunk(2, -1)
    assert torch.isfinite(full).all()
    y32 = mixer.ssm(F.silu(mixer.conv1d(F.pad(x.transpose(1, 2), (mixer.d_conv - 1, 0))).transpose(1, 2)))
    assert (y32 * F.silu(z)).abs().max() > 65504 and y32.abs().max() < 65504            # the precondition: only the product is out of range
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        y = mixer(u)
    assert torch.isfinite(y).all()
    assert (y.float() - full).norm() / full.norm() < 1e-2


def test_scan_output_beyond_fp16_range_stays_finite_under_autocast():
    """The scan output alone out of range (D = 1e5 makes |y| > 65504): it has to reach out_proj in fp32, not be rounded to fp16 on the way."""
    mixer = big_gate_mixer(D=1e5)
    u = torch.randn(2, 32, TINY.d_model)
    with torch.no_grad():
        full = mixer(u)
        with torch.autocast("cpu", dtype=torch.float16):
            y = mixer(u)
        x, _ = mixer.in_proj(u).chunk(2, -1)
        y32 = mixer.ssm(F.silu(mixer.conv1d(F.pad(x.transpose(1, 2), (mixer.d_conv - 1, 0))).transpose(1, 2)))
    assert y32.abs().max() > 65504                                                      # the precondition
    assert torch.isfinite(y).all() and (y.float() - full).norm() / full.norm() < 1e-2


def test_gate_product_beyond_fp16_range_has_finite_gradients_under_autocast():
    """The loss is scaled down so that the true gradients fit fp16 too; what is tested is that the overflow of the product does not poison them."""
    mixer = big_gate_mixer()
    u = torch.randn(2, 32, TINY.d_model)
    grads = {}
    for amp in (False, True):
        mixer.zero_grad()
        with torch.autocast("cpu", dtype=torch.float16, enabled=amp):
            out = mixer(u)
        (out.float().sum() * 1e-4).backward()
        grads[amp] = {n: p.grad.clone() for n, p in mixer.named_parameters()}
    for n, g in grads[True].items():
        assert torch.isfinite(g).all(), n
        assert (g - grads[False][n]).norm() <= 3e-2 * grads[False][n].norm() + 1e-30, n


@pytest.mark.parametrize("D", [2e4, 1e5])          # product out of range / the scan output itself out of range
def test_step_uses_the_same_fp32_gate_as_forward_under_autocast(D):
    mixer = big_gate_mixer(D=D)
    u = torch.randn(1, 6, TINY.d_model)
    with torch.no_grad(), torch.autocast("cpu", dtype=torch.float16):
        state, ys = mixer.init_state(1), []
        for t in range(6):
            y, state = mixer.step(u[:, t], state)
            ys.append(y)
        full = mixer(u)
    assert torch.isfinite(torch.stack(ys, 1)).all()
    assert (torch.stack(ys, 1).float() - full.float()).norm() / full.float().norm() < 1e-2
