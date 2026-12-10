"""Dataclass configs. Every run stores its config as JSON next to its metrics."""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

B_DISC = ("euler", "zoh")


@dataclass(frozen=True)
class MambaConfig:
    d_model: int = 256
    n_layer: int = 4
    vocab_size: int = 256

    d_state: int = 16          # N
    d_conv: int = 4            # depthwise conv kernel
    expand: int = 2            # E; d_inner = E * d_model
    dt_rank: int | None = None  # R; None -> ceil(d_model / 16)

    dt_min: float = 1e-3
    dt_max: float = 1e-1

    b_disc: str = "euler"      # "euler": B_bar = delta*B (official code); "zoh": exact (paper Eq. 4)
    scan: str = "ref"          # scan backend, see mamba/ssm.py
    norm_eps: float = 1e-5

    def __post_init__(self):
        for name in ("d_model", "n_layer", "vocab_size", "d_state", "d_conv", "expand"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.dt_rank is not None and self.dt_rank < 1:
            raise ValueError(f"dt_rank must be >= 1 or None, got {self.dt_rank}")
        if not 0 < self.dt_min <= self.dt_max:
            raise ValueError(f"need 0 < dt_min <= dt_max, got {self.dt_min}, {self.dt_max}")
        if self.b_disc not in B_DISC:
            raise ValueError(f"b_disc must be one of {B_DISC}, got {self.b_disc!r}")

    @property
    def d_inner(self) -> int:
        return self.expand * self.d_model

    @property
    def resolved_dt_rank(self) -> int:
        return self.dt_rank if self.dt_rank is not None else math.ceil(self.d_model / 16)

    @classmethod
    def tiny(cls, **overrides) -> "MambaConfig":
        """Small enough that every test runs on a laptop CPU."""
        base = dict(d_model=16, n_layer=2, vocab_size=32, d_state=4)
        return cls(**{**base, **overrides})


@dataclass(frozen=True)
class RunConfig:
    name: str = "debug"
    seed: int = 0
    out_dir: str = "runs"
    use_wandb: bool = False
    wandb_project: str = "mamba_scratch"


def to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)
