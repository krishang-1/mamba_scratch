"""The reference scan, checked against maths that shares no code with it."""
import math

import pytest
import torch

from conftest import random_ssm_inputs
from mamba.ssm_ref import discretize, selective_scan_ref

F64 = torch.float64


def scalar_oracle(x, delta, A, B, C, D, h0, b_disc):
    """The recurrence on Python floats, one scalar state at a time. No broadcasting to get wrong."""
    b, l, d = x.shape
    n = A.shape[1]
    y = torch.empty(b, l, d, dtype=F64)
    h_last = torch.empty(b, d, n, dtype=F64)
    for i in range(b):
        for j in range(d):
            h = [float(h0[i, j, k]) for k in range(n)]
            for t in range(l):
                dt, out = float(delta[i, t, j]), float(D[j]) * float(x[i, t, j])
                for k in range(n):
                    a = float(A[j, k])
                    b_bar = dt if b_disc == "euler" else (math.exp(dt * a) - 1.0) / a
                    h[k] = math.exp(dt * a) * h[k] + b_bar * float(B[i, t, k]) * float(x[i, t, j])
                    out += float(C[i, t, k]) * h[k]
                y[i, t, j] = out
            h_last[i, j] = torch.tensor(h, dtype=F64)
    return y, h_last


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
@pytest.mark.parametrize("shape", [(1, 1, 1, 1), (2, 7, 3, 4), (3, 5, 4, 2), (1, 33, 2, 16)])
def test_matches_scalar_oracle(shape, b_disc):
    args = random_ssm_inputs(*shape)
    b, _, d, n = shape
    h0 = torch.randn(b, d, n, dtype=F64)
    y, h = selective_scan_ref(*args, h0=h0, b_disc=b_disc)
    y_ref, h_ref = scalar_oracle(*args, h0, b_disc)
    torch.testing.assert_close(y, y_ref, rtol=1e-11, atol=1e-12)
    torch.testing.assert_close(h, h_ref, rtol=1e-11, atol=1e-12)


def test_time_invariant_case_is_a_convolution():
    """With constant delta, B, C the SSM is LTI: y = K * x + D x with K_j = C A_bar^j B_bar."""
    b, l, d, n = 2, 12, 3, 4
    x, delta, A, B, C, D = random_ssm_inputs(b, l, d, n)
    delta, B, C = delta[:1, :1].expand(b, l, d), B[:1, :1].expand(b, l, n), C[:1, :1].expand(b, l, n)
    y, _ = selective_scan_ref(x, delta, A, B, C, D)

    a_bar = torch.exp(delta[0, 0, :, None] * A)
    b_bar = delta[0, 0, :, None] * B[0, 0]
    lag = torch.arange(l, dtype=F64)
    K = (C[0, 0] * b_bar * a_bar ** lag[:, None, None]).sum(-1)         # (l, d)
    expected = D * x
    for t in range(l):
        for s in range(t + 1):
            expected[:, t] += K[t - s] * x[:, s]
    torch.testing.assert_close(y, expected, rtol=1e-11, atol=1e-12)


def test_theorem_1_gated_rnn():
    """Paper Theorem 1: N=1, A=-1, B=1, delta=softplus(v), exact ZOH gives the gated recurrence
    h_t = (1 - g_t) h_{t-1} + g_t x_t with g_t = sigmoid(v_t)."""
    b, l, d = 2, 20, 3
    x, v = torch.randn(b, l, d, dtype=F64), 3 * torch.randn(b, l, d, dtype=F64)
    one = torch.ones(b, l, 1, dtype=F64)
    y, _ = selective_scan_ref(x, torch.nn.functional.softplus(v), -torch.ones(d, 1, dtype=F64),
                              one, one, torch.zeros(d, dtype=F64), b_disc="zoh")
    h, expected, g = torch.zeros(b, d, dtype=F64), [], torch.sigmoid(v)
    for t in range(l):
        h = (1 - g[:, t]) * h + g[:, t] * x[:, t]
        expected.append(h)
    torch.testing.assert_close(y, torch.stack(expected, 1), rtol=1e-11, atol=1e-12)


def test_zoh_is_exact_for_held_input():
    """k ZOH steps of size delta/k equal one step of size delta when x is constant.
    Euler does not have this property; its error must be visible here."""
    x, delta, A, B, _, _ = random_ssm_inputs(b=2, l=1)
    delta, B = delta[:, 0] + 0.1, B[:, 0]

    def run(k, b_disc):
        h = torch.zeros(2, 3, 4, dtype=F64)
        A_bar, B_bar = discretize(delta / k, A, B, b_disc)
        for _ in range(k):
            h = A_bar * h + B_bar * x[:, 0, :, None]
        return h

    torch.testing.assert_close(run(50, "zoh"), run(1, "zoh"), rtol=1e-10, atol=1e-12)
    assert (run(1, "euler") - run(1, "zoh")).abs().max() > 1e-2


def test_euler_is_the_first_order_term_of_zoh():
    """B_zoh / B_euler = (e^z - 1)/z = 1 + z/2 + O(z^2), z = delta*A."""
    A, B = -torch.arange(1, 17, dtype=F64)[None], torch.ones(1, 16, dtype=F64)
    for dt in (1e-3, 1e-4):
        delta = torch.tensor([[dt]], dtype=F64)
        ratio = discretize(delta, A, B, "zoh")[1] / discretize(delta, A, B, "euler")[1]
        z = dt * A
        assert ((ratio - (1 + z / 2)).abs() <= z.pow(2)[None] / 6 + 1e-12).all()


def test_state_carries_across_chunks():
    x, delta, A, B, C, D = random_ssm_inputs(l=11)
    full, h_full = selective_scan_ref(x, delta, A, B, C, D)
    y1, h = selective_scan_ref(x[:, :4], delta[:, :4], A, B[:, :4], C[:, :4], D)
    y2, h = selective_scan_ref(x[:, 4:], delta[:, 4:], A, B[:, 4:], C[:, 4:], D, h0=h)
    torch.testing.assert_close(torch.cat([y1, y2], 1), full)
    torch.testing.assert_close(h, h_full)


@pytest.mark.parametrize("b_disc", ["euler", "zoh"])
def test_gradcheck(b_disc):
    args = random_ssm_inputs(b=2, l=4, d=2, n=3)
    h0 = torch.randn(2, 2, 3, dtype=F64)
    inputs = tuple(t.requires_grad_() for t in (*args, h0))
    assert torch.autograd.gradcheck(lambda *a: selective_scan_ref(*a, b_disc=b_disc), inputs)


def test_fp32_tracks_fp64_over_a_long_sequence():
    args = random_ssm_inputs(b=1, l=2048, d=4, n=8)
    y64, _ = selective_scan_ref(*args)
    y32, _ = selective_scan_ref(*(a.float() for a in args))
    assert (y32 - y64).norm() / y64.norm() < 1e-5


def test_half_precision_input_keeps_an_fp32_state():
    args = random_ssm_inputs(l=64)
    y, h = selective_scan_ref(*(a.half() for a in args))
    assert y.dtype == torch.float16 and h.dtype == torch.float32
    exact, _ = selective_scan_ref(*(a.half().double() for a in args))  # same rounded inputs
    assert (y.double() - exact).norm() / exact.norm() < 1e-3           # output rounding only
