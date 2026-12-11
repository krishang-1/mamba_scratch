"""Each ablation switch must change exactly what it claims and nothing else."""
import math

import pytest
import torch

from mamba import MambaConfig, MambaLM
from mamba.baseline import mamba_params
from mamba.ssm import SelectiveSSM

BASE = MambaConfig.tiny()
IDS = torch.randint(32, (2, 24))


def names(cfg):
    return {k: tuple(p.shape) for k, p in MambaLM(cfg).named_parameters()}


def ssm_params_for(cfg, x):
    torch.manual_seed(0)
    return SelectiveSSM(cfg).ssm_params(x)


def test_defaults_are_the_paper_model():
    base = names(BASE)
    assert any("x_proj" in k for k in base) and any("dt_proj" in k for k in base) and any("conv1d" in k for k in base)
    assert not any(k.endswith(("dt_bias", "B_fixed", "C_fixed")) for k in base)


def test_non_selective_delta_ignores_the_input():
    cfg = MambaConfig.tiny(selective_delta=False)
    x1, x2 = torch.randn(2, 5, cfg.d_inner), torch.randn(2, 5, cfg.d_inner)
    (d1, A1, B1, C1, _), (d2, _, B2, C2, _) = ssm_params_for(cfg, x1), ssm_params_for(cfg, x2)
    assert torch.equal(d1, d2) and d1.shape == (2, 5, cfg.d_inner)       # same delta whatever x is
    assert not torch.equal(B1, B2) and not torch.equal(C1, C2)            # B and C still selective
    assert not any("dt_proj" in k for k in names(cfg)) and any(k.endswith("dt_bias") for k in names(cfg))


def test_non_selective_B_and_C_ignore_the_input():
    for which in ("B", "C"):
        cfg = MambaConfig.tiny(**{f"selective_{which}": False})
        x1, x2 = torch.randn(2, 5, cfg.d_inner), torch.randn(2, 5, cfg.d_inner)
        p1, p2 = ssm_params_for(cfg, x1), ssm_params_for(cfg, x2)
        fixed = {"B": 2, "C": 3}[which]
        other = {"B": 3, "C": 2}[which]
        assert torch.equal(p1[fixed], p2[fixed]) and not torch.equal(p1[other], p2[other])
        assert not torch.equal(p1[0], p2[0])                              # delta still selective


def test_fixed_B_and_C_are_the_learned_parameters():
    cfg = MambaConfig.tiny(selective_B=False, selective_C=False)
    ssm = SelectiveSSM(cfg)
    with torch.no_grad():
        ssm.B_fixed.copy_(torch.arange(1.0, cfg.d_state + 1))
        ssm.C_fixed.copy_(-torch.arange(1.0, cfg.d_state + 1))
    x = torch.randn(2, 3, cfg.d_inner)
    _, _, B, C, _ = ssm.ssm_params(x)
    assert torch.equal(B[1, 2], torch.arange(1.0, cfg.d_state + 1)) and torch.equal(C[0, 0], -torch.arange(1.0, cfg.d_state + 1))
    y = ssm(x)
    y.sum().backward()
    assert ssm.B_fixed.grad.abs().sum() > 0 and ssm.C_fixed.grad.abs().sum() > 0


def test_selective_parts_are_the_only_ones_that_depend_on_the_input_in_the_s4_corner():
    cfg = MambaConfig.tiny(selective_delta=False, selective_B=False, selective_C=False)
    assert not any("x_proj" in k for k in names(cfg))
    x1, x2 = torch.randn(1, 4, cfg.d_inner), torch.randn(1, 4, cfg.d_inner)
    p1, p2 = ssm_params_for(cfg, x1), ssm_params_for(cfg, x2)
    assert all(torch.equal(a, b) for a, b in zip(p1, p2))                 # LTI: the SSM parameters are constants
    MambaLM(cfg)(IDS).sum().backward()                                     # and the model still trains


def test_switch_parameter_deltas_are_exact():
    d, n, r, e, L = BASE.d_inner, BASE.d_state, BASE.resolved_dt_rank, BASE.d_model, BASE.n_layer
    base = MambaLM(BASE).num_params()
    # delta fixed: lose x_proj's r columns and dt_proj (r*d + d bias), gain a bias vector d
    assert MambaLM(MambaConfig.tiny(selective_delta=False)).num_params() == base - L * (d * r + r * d + d - d)
    assert MambaLM(MambaConfig.tiny(selective_B=False)).num_params() == base - L * (d * n - n)
    assert MambaLM(MambaConfig.tiny(selective_C=False)).num_params() == base - L * (d * n - n)
    assert MambaLM(MambaConfig.tiny(use_conv=False)).num_params() == base - L * (d * BASE.d_conv + d)


def test_conv_switch_removes_exactly_the_conv():
    cfg = MambaConfig.tiny(use_conv=False)
    assert not any("conv1d" in k for k in names(cfg))
    assert {k for k in names(BASE) if "conv1d" not in k} == set(names(cfg))
    # run the real mixer and capture what reaches the SSM: without the conv, position t sees only token t
    seen = {}
    model = MambaLM(cfg)
    model.layers[0].mixer.ssm.register_forward_pre_hook(lambda m, args: seen.setdefault("x", []).append(args[0].detach()))
    u = torch.randn(1, 6, cfg.d_model)
    u2 = u.clone()
    u2[0, 2] += 1.0
    layer = model.layers[0].mixer
    layer(u), layer(u2)
    x1, x2 = seen["x"]
    assert torch.equal(x1[0, 3], x2[0, 3]) and not torch.equal(x1[0, 2], x2[0, 2])
    seen.clear()
    with_conv = MambaLM(BASE).layers[0].mixer
    with_conv.ssm.register_forward_pre_hook(lambda m, args: seen.setdefault("x", []).append(args[0].detach()))
    u3 = torch.randn(1, 6, BASE.d_model)
    u4 = u3.clone()
    u4[0, 2] += 1.0
    with_conv(u3), with_conv(u4)
    assert not torch.equal(seen["x"][0][0, 3], seen["x"][1][0, 3])      # with the conv the neighbour does leak in


@pytest.mark.parametrize("kw", [dict(selective_delta=False), dict(selective_B=False), dict(selective_C=False),
                                dict(use_conv=False), dict(selective_delta=False, selective_B=False, selective_C=False, use_conv=False)])
def test_step_still_matches_forward_for_every_switch(kw):
    model = MambaLM(MambaConfig.tiny(**kw)).eval()
    full = model(IDS)
    states = model.init_state(2)
    out = []
    for t in range(IDS.shape[1]):
        logits, states = model.step(IDS[:, t], states)
        out.append(logits)
    torch.testing.assert_close(torch.stack(out, 1), full, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("kw", [dict(selective_delta=False), dict(selective_B=False), dict(selective_C=False), dict(use_conv=False)])
def test_fast_scan_agrees_with_reference_for_every_switch(kw):
    ref = MambaLM(MambaConfig.tiny(scan="ref", **kw))
    fast = MambaLM(MambaConfig.tiny(scan="fast", **kw))
    fast.load_state_dict(ref.state_dict())
    torch.testing.assert_close(fast(IDS), ref(IDS), rtol=1e-4, atol=1e-5)


def test_d_state_and_delta_range_switches():
    for n in (1, 4, 32):
        cfg = MambaConfig.tiny(d_state=n)
        assert MambaLM(cfg).num_params() == mamba_params(cfg)
        assert MambaLM(cfg).layers[0].mixer.ssm.A_log.shape[1] == n
    narrow = SelectiveSSM(MambaConfig.tiny(dt_min=0.05, dt_max=0.06))
    lo, hi = torch.nn.functional.softplus(narrow.dt_proj.bias).aminmax()
    assert 0.05 - 1e-6 <= lo and hi <= 0.06 + 1e-6


def test_b_disc_switch_changes_only_the_discretisation():
    e = MambaLM(MambaConfig.tiny(b_disc="euler"))
    z = MambaLM(MambaConfig.tiny(b_disc="zoh"))
    z.load_state_dict(e.state_dict())
    assert {k: v.shape for k, v in e.state_dict().items()} == {k: v.shape for k, v in z.state_dict().items()}
    assert (e(IDS) - z(IDS)).abs().max() > 1e-6                            # and the outputs do differ


def legacy_mambalm_state(cfg):
    """Every tensor of a MambaLM built the way the code did before the ablation switches existed, from plain torch modules,
    drawing random numbers in the original order: embedding; then per layer in_proj, conv1d, x_proj, dt_proj (default
    inits), dt_proj.weight uniform_, the delta-bias draw, out_proj; then the embedding re-init and the residual scaling."""
    d, n, r = cfg.d_inner, cfg.d_state, cfg.resolved_dt_rank
    lin = torch.nn.Linear
    embed = torch.nn.Embedding(cfg.vocab_size, cfg.d_model)
    state = {}
    for i in range(cfg.n_layer):
        in_proj = lin(cfg.d_model, 2 * d, bias=False)
        conv = torch.nn.Conv1d(d, d, cfg.d_conv, groups=d, bias=True)
        x_proj = lin(d, r + 2 * n, bias=False)
        dt_proj = lin(r, d, bias=True)
        std = r ** -0.5
        with torch.no_grad():
            dt_proj.weight.uniform_(-std, std)
            u = torch.rand_like(dt_proj.bias)
            dt = torch.exp(math.log(cfg.dt_min) + u * (math.log(cfg.dt_max) - math.log(cfg.dt_min)))
            dt_proj.bias.copy_(dt + torch.log(-torch.expm1(-dt)))       # inverse softplus
        out_proj = lin(d, cfg.d_model, bias=False)
        k = f"layers.{i}."
        state.update({
            k + "norm.weight": torch.ones(cfg.d_model),
            k + "mixer.in_proj.weight": in_proj.weight, k + "mixer.conv1d.weight": conv.weight,
            k + "mixer.conv1d.bias": conv.bias,
            k + "mixer.ssm.A_log": torch.log(torch.arange(1, n + 1, dtype=torch.float32)).repeat(d, 1),
            k + "mixer.ssm.D": torch.ones(d),
            k + "mixer.ssm.x_proj.weight": x_proj.weight, k + "mixer.ssm.dt_proj.weight": dt_proj.weight,
            k + "mixer.ssm.dt_proj.bias": dt_proj.bias, k + "mixer.out_proj.weight": out_proj.weight,
        })
    torch.nn.init.normal_(embed.weight, std=0.02)
    for i in range(cfg.n_layer):
        with torch.no_grad():
            state[f"layers.{i}.mixer.out_proj.weight"] = state[f"layers.{i}.mixer.out_proj.weight"] / math.sqrt(cfg.n_layer)
    state["embed.weight"] = embed.weight
    state["norm.weight"] = torch.ones(cfg.d_model)
    return state


@pytest.mark.parametrize("cfg", [BASE, MambaConfig.tiny(n_layer=3, d_state=5, b_disc="zoh")], ids=["tiny", "3-layer-zoh"])
def test_default_initialisation_keeps_the_original_random_draw_order(cfg):
    """Every tensor of MambaLM (embedding, norms, in_proj, conv, A_log, D, x_proj, dt_proj, out_proj; all layers) must equal,
    exactly and in the same process, the tensors the pre-switch construction produces from the same seed. A hard-coded golden
    value would not do: torch builds differ in the 7th digit even for uniform draws (laptop torch 2.15 vs Kaggle torch 2.11)."""
    torch.manual_seed(7)
    model = MambaLM(cfg)
    torch.manual_seed(7)
    legacy = legacy_mambalm_state(cfg)
    got = model.state_dict()
    assert set(got) == set(legacy)                                     # no extra parameter or buffer by default
    for k, v in legacy.items():
        assert got[k].shape == v.shape and torch.equal(got[k], v), k


def test_mamba_params_refuses_ablated_configs():
    with pytest.raises(ValueError):
        mamba_params(MambaConfig.tiny(use_conv=False))
