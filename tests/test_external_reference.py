"""Optional cross-checks against the official scan and block. Skipped without mamba_ssm.

This is the only place in the repo that may import mamba_ssm (plus, later, the benchmark script).
"""
import pytest
import torch

from conftest import random_ssm_inputs
from mamba import MambaConfig, MambaMixer
from mamba.ssm_ref import selective_scan_ref

official = pytest.importorskip("mamba_ssm.ops.selective_scan_interface")


def test_matches_official_reference_outputs_and_gradients():
    args = [a.requires_grad_() for a in random_ssm_inputs(b=2, l=64, d=4, n=8, dtype=torch.float32)]
    x, delta, A, B, C, D = args
    ours, _ = selective_scan_ref(*args, b_disc="euler")
    theirs = official.selective_scan_ref(x.mT, delta.mT, A, B.mT, C.mT, D).mT
    torch.testing.assert_close(ours, theirs, rtol=1e-5, atol=1e-5)
    w = torch.randn_like(ours)
    for g, h in zip(torch.autograd.grad((ours * w).sum(), args),
                    torch.autograd.grad((theirs * w).sum(), args)):
        assert (g - h).norm() / h.norm() < 1e-5


@pytest.mark.parametrize("d_model, d_state, d_conv", [(32, 16, 4), (48, 8, 3)])
def test_block_matches_official_block_with_the_same_weights(monkeypatch, d_model, d_state, d_conv):
    simple = pytest.importorskip("mamba_ssm.modules.mamba_simple")
    # The official block calls a CUDA kernel; swap in the official CPU reference for it.
    monkeypatch.setattr(simple, "selective_scan_fn", official.selective_scan_ref)
    ours = MambaMixer(MambaConfig(d_model=d_model, d_state=d_state, d_conv=d_conv))
    theirs = simple.Mamba(d_model, d_state=d_state, d_conv=d_conv, use_fast_path=False)
    theirs.load_state_dict({k.replace("ssm.", ""): v for k, v in ours.state_dict().items()})

    u = torch.randn(2, 50, d_model)
    a, b = ours(u), theirs(u)
    assert (a - b).norm() / b.norm() < 1e-6
    w = torch.randn_like(a)
    (a * w).sum().backward()
    (b * w).sum().backward()
    grads = {k: p.grad for k, p in theirs.named_parameters()}
    for name, p in ours.named_parameters():
        g = grads[name.replace("ssm.", "")]
        assert (p.grad - g).norm() / g.norm() < 1e-5, name
