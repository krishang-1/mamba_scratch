"""The kernel's per-lane algorithm (mamba/ssm_lanes.py) against the reference, in fp64 on CPU."""
import pytest
import torch

from conftest import random_ssm_inputs
from mamba.ssm_lanes import lanes_backward, lanes_forward
from mamba.ssm_ref import selective_scan_ref

F64 = torch.float64
NAMES = ("dx", "ddelta", "dA", "dB", "dC", "dD", "dh0")


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
@pytest.mark.parametrize("shape,chunk", [((1, 1, 1, 1), 4), ((2, 9, 3, 4), 4), ((2, 8, 2, 3), 8), ((1, 13, 2, 1), 5), ((2, 10, 3, 16), 64)])
def test_lane_algorithm_matches_reference(shape, chunk, b_disc):
    b, l, d, n = shape
    args = random_ssm_inputs(b, l, d, n)
    h0 = torch.randn(b, d, n, dtype=F64)
    gy, gh = torch.randn(b, l, d, dtype=F64), torch.randn(b, d, n, dtype=F64)
    leaves = [t.clone().requires_grad_() for t in (*args, h0)]
    y, h = selective_scan_ref(*leaves[:6], h0=leaves[6], b_disc=b_disc)
    ((y * gy).sum() + (h * gh).sum()).backward()
    want = [leaves[i].grad for i in (0, 1, 2, 3, 4, 5, 6)]

    y1, h1, bounds = lanes_forward(*args, h0=h0, b_disc=b_disc, chunk=chunk)
    assert rel(y1, y.detach()) < 1e-10 and rel(h1, h.detach()) < 1e-10
    got = lanes_backward(gy, gh, *args, bounds, b_disc=b_disc, chunk=chunk)
    for name, a, r in zip(NAMES, got, want):
        assert rel(a, r) < 1e-10, name
