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
    assert y.dtype == torch.float16
    assert delta.dtype == state.h.dtype == torch.float32
    assert (y.float() - full).norm() / full.norm() < 1e-2


def test_rmsnorm():
    x = 1000 * torch.randn(4, 5, 64)
    y = RMSNorm(64)(x)
    torch.testing.assert_close(y.pow(2).mean(-1), torch.ones(4, 5))
    # x^2 overflows fp16; done in fp16, rsqrt(inf) = 0 would silently return zeros.
    torch.testing.assert_close(RMSNorm(64)(x.half()).float(), y, rtol=2e-3, atol=2e-3)
