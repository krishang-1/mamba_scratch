"""Pre-norm causal transformer: the comparison model for MambaLM. RMSNorm, RoPE, SwiGLU, tied head, KV cache."""
from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .block import RMSNorm
from .config import MambaConfig, TransformerConfig


def rope_tables(head_dim: int, positions: Tensor, base: float) -> tuple[Tensor, Tensor]:
    """cos, sin of position * theta_i, theta_i = base^(-2i/head_dim); shape (len(positions), head_dim/2)."""
    inv = base ** (-torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim)
    ang = positions.float()[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x: Tensor, cos: Tensor, sin: Tensor) -> Tensor:
    """x (b, h, l, hd): rotate the pair (x_i, x_{i+hd/2}) by the angle of its position. Relative offsets only matter
    in q.k because a rotation by p then by -q composes to a rotation by p-q."""
    x1, x2 = x.float().chunk(2, dim=-1)
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).to(x.dtype)


class KVCache(NamedTuple):
    k: Tensor    # (b, h, max_len, hd)
    v: Tensor
    length: int  # tokens stored so far


class Attention(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.h, self.hd, self.base = cfg.n_head, cfg.head_dim, cfg.rope_base
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def _split(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        b, l, _ = x.shape
        q, k, v = self.qkv(x).view(b, l, 3, self.h, self.hd).permute(2, 0, 3, 1, 4)
        return q, k, v                                      # each (b, h, l, hd)

    def forward(self, x: Tensor) -> Tensor:
        b, l, d = x.shape
        q, k, v = self._split(x)
        cos, sin = rope_tables(self.hd, torch.arange(l, device=x.device), self.base)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(b, l, d))

    def step(self, x: Tensor, cache: KVCache) -> tuple[Tensor, KVCache]:
        """x (b, 1, d): one new token at position cache.length."""
        b, _, d = x.shape
        q, k, v = self._split(x)
        pos = torch.tensor([cache.length], device=x.device)
        cos, sin = rope_tables(self.hd, pos, self.base)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        n = cache.length
        if n >= cache.k.shape[2]:
            raise ValueError(f"KV cache is full ({n} tokens)")
        cache.k[:, :, n:n + 1], cache.v[:, :, n:n + 1] = k, v
        y = F.scaled_dot_product_attention(q, cache.k[:, :, :n + 1], cache.v[:, :, :n + 1])   # no mask: all past
        return self.out(y.transpose(1, 2).reshape(b, 1, d)), KVCache(cache.k, cache.v, n + 1)


class SwiGLU(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        f = cfg.resolved_d_ff
        self.w1, self.w3 = nn.Linear(cfg.d_model, f, bias=False), nn.Linear(cfg.d_model, f, bias=False)
        self.w2 = nn.Linear(f, cfg.d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class Block(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.n1, self.n2 = RMSNorm(cfg.d_model, cfg.norm_eps), RMSNorm(cfg.d_model, cfg.norm_eps)
        self.attn, self.mlp = Attention(cfg), SwiGLU(cfg)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.attn(self.n1(x))
        return x + self.mlp(self.n2(x))

    def step(self, x: Tensor, cache: KVCache) -> tuple[Tensor, KVCache]:
        a, cache = self.attn.step(self.n1(x), cache)
        x = x + a
        return x + self.mlp(self.n2(x)), cache


class TransformerLM(nn.Module):
    def __init__(self, cfg: TransformerConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        with torch.no_grad():   # two residual additions per layer
            for layer in self.layers:
                layer.attn.out.weight /= math.sqrt(2 * cfg.n_layer)
                layer.mlp.w2.weight /= math.sqrt(2 * cfg.n_layer)

    def _head(self, x: Tensor) -> Tensor:
        return F.linear(self.norm(x), self.embed.weight)

    def forward(self, ids: Tensor) -> Tensor:
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x)
        return self._head(x)

    def init_cache(self, batch: int, max_len: int) -> list[KVCache]:
        p = next(self.parameters())
        shape = (batch, self.cfg.n_head, max_len, self.cfg.head_dim)
        return [KVCache(p.new_zeros(shape), p.new_zeros(shape), 0) for _ in self.layers]

    def step(self, ids: Tensor, caches: list[KVCache]) -> tuple[Tensor, list[KVCache]]:
        """ids (b,) one token -> logits (b, vocab), updated caches."""
        x = self.embed(ids).unsqueeze(1)
        new = []
        for layer, cache in zip(self.layers, caches, strict=True):
            x, cache = layer.step(x, cache)
            new.append(cache)
        return self._head(x)[:, 0], new

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


def transformer_params(cfg: TransformerConfig) -> int:
    d, f = cfg.d_model, cfg.resolved_d_ff
    return cfg.vocab_size * d + cfg.n_layer * (4 * d * d + 3 * d * f + 2 * d) + d


def mamba_params(cfg: MambaConfig) -> int:
    if not (cfg.selective_delta and cfg.selective_B and cfg.selective_C and cfg.use_conv):
        raise ValueError("mamba_params only counts the default architecture; use MambaLM(cfg).num_params() for ablated configs")
    d, n, r, e = cfg.d_inner, cfg.d_state, cfg.resolved_dt_rank, cfg.d_model
    mixer = e * 2 * d + d * cfg.d_conv + d + d * n + d + d * (r + 2 * n) + r * d + d + d * e
    return cfg.vocab_size * e + cfg.n_layer * (mixer + e) + e


def match_to_mamba(mcfg: MambaConfig, d_model: int, n_layer: int, n_head: int, tol: float = 0.03) -> TransformerConfig:
    """Transformer of the given width, depth and heads whose d_ff (a multiple of 8) makes its parameter count equal to
    MambaLM's within `tol`. Raises if that is impossible, e.g. attention and embeddings alone exceed the target."""
    target = mamba_params(mcfg)
    d = d_model
    fixed = mcfg.vocab_size * d + n_layer * (4 * d * d + 2 * d) + d           # everything except the SwiGLU weights
    f = round((target - fixed) / (3 * d * n_layer) / 8) * 8
    if f < 8:
        raise ValueError(f"cannot reach {target} parameters with d_model={d}, n_layer={n_layer}: the rest is {fixed}")
    cfg = TransformerConfig(d_model=d, n_layer=n_layer, n_head=n_head, vocab_size=mcfg.vocab_size, d_ff=f)
    if abs(transformer_params(cfg) - target) / target > tol:
        raise ValueError(f"closest d_ff={f} gives {transformer_params(cfg)} parameters, target {target}")
    return cfg
