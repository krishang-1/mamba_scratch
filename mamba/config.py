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

    # Ablation switches (defaults = the paper's model). False makes the quantity a learned constant per channel / state
    # instead of a function of the input; use_conv=False removes the depthwise causal convolution.
    selective_delta: bool = True
    selective_B: bool = True
    selective_C: bool = True
    use_conv: bool = True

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
class TransformerConfig:
    """Pre-norm causal transformer: RMSNorm, RoPE, SwiGLU, tied head. The comparison baseline for MambaLM."""
    d_model: int = 256
    n_layer: int = 4
    n_head: int = 4
    vocab_size: int = 256
    d_ff: int | None = None    # SwiGLU hidden width; None -> about 8/3 d_model, rounded up to a multiple of 8
    rope_base: float = 10000.0
    norm_eps: float = 1e-5

    def __post_init__(self):
        for name in ("d_model", "n_layer", "n_head", "vocab_size"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be >= 1, got {getattr(self, name)}")
        if self.d_model % self.n_head or (self.d_model // self.n_head) % 2:
            raise ValueError("d_model must be divisible by n_head and give an even head size (RoPE rotates pairs)")
        if self.d_ff is not None and self.d_ff < 1:
            raise ValueError(f"d_ff must be >= 1 or None, got {self.d_ff}")

    @property
    def resolved_d_ff(self) -> int:
        return self.d_ff if self.d_ff is not None else -(-(8 * self.d_model // 3) // 8) * 8

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head

    @classmethod
    def tiny(cls, **overrides) -> "TransformerConfig":
        base = dict(d_model=16, n_layer=2, n_head=2, vocab_size=32)
        return cls(**{**base, **overrides})


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 1000
    batch_size: int = 32
    lr: float = 1e-3
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1     # not applied to A_log, D, norm scales or biases (see train.param_groups)
    warmup_steps: int = 50
    min_lr_frac: float = 0.1      # cosine decays to lr * min_lr_frac
    grad_clip: float = 1.0
    amp: bool = True              # fp16 autocast + GradScaler on CUDA; ignored on CPU
    log_every: int = 10
    eval_every: int = 100
    eval_batches: int = 8
    ckpt_every: int = 200
    seed: int = 0
    headroom_every: int = 500     # log the largest |activation| as a fraction of the fp16 maximum every this many steps (0 = off); read-only

    def __post_init__(self):
        if self.steps < 1 or self.batch_size < 1 or self.warmup_steps < 0 or not 0 <= self.min_lr_frac <= 1:
            raise ValueError("bad TrainConfig")


@dataclass(frozen=True)
class RunConfig:
    name: str = "debug"
    seed: int = 0
    out_dir: str = "runs"
    use_wandb: bool = False
    wandb_project: str = "mamba_scratch"


def to_dict(cfg) -> dict:
    return dataclasses.asdict(cfg)
