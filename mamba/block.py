"""Mamba block (paper Figure 3): gated branch pair around a causal conv and the SSM."""
from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import MambaConfig
from .ssm import SelectiveSSM
from .ssm_ref import scan_dtype


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: Tensor) -> Tensor:
        z = x.to(scan_dtype(x))  # x^2 overflows fp16 at |x| > 255
        z = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + self.eps)
        return (z * self.weight).to(x.dtype)


class MambaState(NamedTuple):
    """Everything one layer carries between tokens. Its size does not depend on position."""
    conv: Tensor  # (b, d_inner, d_conv - 1): the last conv inputs
    h: Tensor     # (b, d_inner, d_state)


class MambaMixer(nn.Module):
    def __init__(self, cfg: MambaConfig):
        super().__init__()
        d = cfg.d_inner
        self.d_inner, self.d_conv, self.d_state = d, cfg.d_conv, cfg.d_state
        self.in_proj = nn.Linear(cfg.d_model, 2 * d, bias=False)
        self.conv1d = nn.Conv1d(d, d, cfg.d_conv, groups=d, bias=True) if cfg.use_conv else None  # padded by hand below
        self.ssm = SelectiveSSM(cfg)
        self.out_proj = nn.Linear(d, cfg.d_model, bias=False)

    def forward(self, u: Tensor) -> Tensor:
        """u (b, l, d_model) -> (b, l, d_model)."""
        x, z = self.in_proj(u).chunk(2, dim=-1)                    # each (b, l, d_inner)
        if self.conv1d is not None:
            x = F.pad(x.transpose(1, 2), (self.d_conv - 1, 0))     # left pad only: causal
            x = self.conv1d(x).transpose(1, 2)
        x = F.silu(x)
        y = self.ssm(x)
        return self.out_proj(y * F.silu(z))

    def init_state(self, batch: int) -> MambaState:
        w = self.in_proj.weight
        return MambaState(
            conv=w.new_zeros(batch, self.d_inner, self.d_conv - 1 if self.conv1d is not None else 0),
            h=w.new_zeros(batch, self.d_inner, self.d_state, dtype=scan_dtype(w)),
        )

    def step(self, u: Tensor, state: MambaState) -> tuple[Tensor, MambaState]:
        """u (b, d_model), one token -> (b, d_model), new state."""
        x, z = self.in_proj(u).chunk(2, dim=-1)
        if self.conv1d is not None:
            window = torch.cat([state.conv, x.unsqueeze(-1)], dim=-1)  # (b, d_inner, d_conv)
            x, conv = self.conv1d(window).squeeze(-1), window[..., 1:]
        else:
            conv = state.conv
        y, h = self.ssm.step(F.silu(x), state.h)
        return self.out_proj(y * F.silu(z)), MambaState(conv, h)


class ResidualBlock(nn.Module):
    """u + Mixer(RMSNorm(u))."""

    def __init__(self, cfg: MambaConfig):
        super().__init__()
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        self.mixer = MambaMixer(cfg)

    def forward(self, u: Tensor) -> Tensor:
        return u + self.mixer(self.norm(u))

    def step(self, u: Tensor, state: MambaState) -> tuple[Tensor, MambaState]:
        y, state = self.mixer.step(self.norm(u), state)
        return u + y, state
