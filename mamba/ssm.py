"""The selective SSM layer: owns the parameters, produces (delta, B, C) from x, calls a scan.

Scan backends are pure functions with the signature of selective_scan_ref, so swapping in the
Phase 2 scan or the Phase 3 kernel does not touch the parameters or a checkpoint.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import MambaConfig
from .ssm_ref import scan_dtype, selective_scan_ref, ssm_step
from .ssm_scan import selective_scan_fast
from .ssm_triton import selective_scan_triton

SCANS = {"ref": selective_scan_ref, "fast": selective_scan_fast, "kernel": selective_scan_triton}


def inverse_softplus(y: Tensor) -> Tensor:
    """x with softplus(x) = y.  x = log(e^y - 1) = y + log(1 - e^-y), stable for small y."""
    return y + torch.log(-torch.expm1(-y))


class SelectiveSSM(nn.Module):
    def __init__(self, cfg: MambaConfig):
        super().__init__()
        if cfg.scan not in SCANS:
            raise ValueError(f"unknown scan {cfg.scan!r}; available: {sorted(SCANS)}")
        self.b_disc = cfg.b_disc
        self.scan = SCANS[cfg.scan]
        self.d_state = cfg.d_state
        self.dt_rank = cfg.resolved_dt_rank
        d = cfg.d_inner

        # S4D-real: A_n = -(n+1). Storing log(-A) keeps A < 0, i.e. A_bar in (0, 1), always.
        n = torch.arange(1, cfg.d_state + 1, dtype=torch.get_default_dtype())
        self.A_log = nn.Parameter(torch.log(n).repeat(d, 1))
        self.D = nn.Parameter(torch.ones(d))

        # One projection for the selective parts of (low-rank delta, B, C), then delta: R -> d_inner with a bias.
        # A part that is not selective becomes a learned constant instead (ablation); with the defaults the
        # parameters are exactly those of the paper's layer.
        self.sel_delta, self.sel_B, self.sel_C = cfg.selective_delta, cfg.selective_B, cfg.selective_C
        n_proj = (self.dt_rank if self.sel_delta else 0) + (cfg.d_state if self.sel_B else 0) + (cfg.d_state if self.sel_C else 0)
        self.x_proj = nn.Linear(d, n_proj, bias=False) if n_proj else None
        if self.sel_delta:
            self.dt_proj = nn.Linear(self.dt_rank, d, bias=True)
        else:
            self.dt_bias = nn.Parameter(torch.empty(d))
        if not self.sel_B:
            self.B_fixed = nn.Parameter(torch.ones(cfg.d_state))                     # S4D-style constant B = 1
        if not self.sel_C:
            self.C_fixed = nn.Parameter(torch.randn(cfg.d_state) * cfg.d_state ** -0.5)
        self._init_dt(cfg.dt_min, cfg.dt_max)

    @torch.no_grad()
    def _init_dt(self, dt_min: float, dt_max: float) -> None:
        # delta = softplus(W z + bias). Choose the bias so that softplus(bias) is log-uniform in
        # [dt_min, dt_max]: 1/delta is a channel's memory length, so this spreads the channels
        # evenly over the decades from 1/dt_max to 1/dt_min steps.
        if self.sel_delta:
            std = self.dt_rank ** -0.5
            self.dt_proj.weight.uniform_(-std, std)      # drawn first, as before the ablation switches existed
        u = torch.rand(self.D.shape[0])
        dt = torch.exp(math.log(dt_min) + u * (math.log(dt_max) - math.log(dt_min)))
        (self.dt_proj.bias if self.sel_delta else self.dt_bias).copy_(inverse_softplus(dt))

    def ssm_params(self, x: Tensor) -> tuple[Tensor, ...]:
        """x (..., d) -> delta (..., d), A (d, n), B (..., n), C (..., n), D (d,), all >= fp32."""
        sizes = [self.dt_rank if self.sel_delta else 0, self.d_state if self.sel_B else 0, self.d_state if self.sel_C else 0]
        parts = iter(self.x_proj(x).split([s_ for s_ in sizes if s_], dim=-1)) if self.x_proj is not None else iter(())
        dt = next(parts) if self.sel_delta else None
        B = next(parts) if self.sel_B else self.B_fixed.expand(*x.shape[:-1], -1)
        C = next(parts) if self.sel_C else self.C_fixed.expand(*x.shape[:-1], -1)
        dtype = scan_dtype(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            # delta enters through exp(delta A), so it is formed in fp32 even under fp16 autocast.
            if self.sel_delta:
                pre = F.linear(dt.to(dtype), self.dt_proj.weight.to(dtype), self.dt_proj.bias.to(dtype))
            else:
                pre = self.dt_bias.to(dtype).expand(*x.shape[:-1], -1)
            delta = F.softplus(pre)
            A = -torch.exp(self.A_log.to(dtype))
        return delta, A, B.to(dtype), C.to(dtype), self.D.to(dtype)

    def forward(self, x: Tensor) -> Tensor:
        """x (b, l, d) -> y (b, l, d)."""
        delta, A, B, C, D = self.ssm_params(x)
        y, _ = self.scan(x, delta, A, B, C, D, b_disc=self.b_disc)
        return y

    def step(self, x: Tensor, h: Tensor) -> tuple[Tensor, Tensor]:
        """x (b, d), h (b, d, n) -> y (b, d), new h."""
        delta, A, B, C, D = self.ssm_params(x)
        with torch.autocast(device_type=x.device.type, enabled=False):
            y, h = ssm_step(x.to(scan_dtype(x)), delta, A, B, C, D, h, self.b_disc)
        return y.to(x.dtype), h
