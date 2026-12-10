import pytest
import torch


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def random_ssm_inputs(b=2, l=7, d=3, n=4, dtype=torch.float64):
    """Random scan inputs with delta > 0 and A < 0, over the range the model uses at init."""
    x = torch.randn(b, l, d, dtype=dtype)
    delta = torch.exp(torch.empty(b, l, d, dtype=dtype).uniform_(-7.0, 0.0))  # ~[1e-3, 1]
    A = -torch.exp(torch.empty(d, n, dtype=dtype).uniform_(-1.0, 2.5))
    B, C = torch.randn(b, l, n, dtype=dtype), torch.randn(b, l, n, dtype=dtype)
    D = torch.randn(d, dtype=dtype)
    return x, delta, A, B, C, D
