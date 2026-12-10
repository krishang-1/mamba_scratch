"""MambaLM: embedding -> N residual blocks -> RMSNorm -> tied head."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .block import MambaState, ResidualBlock, RMSNorm
from .config import MambaConfig


class MambaLM(nn.Module):
    def __init__(self, cfg: MambaConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(ResidualBlock(cfg) for _ in range(cfg.n_layer))
        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)

        nn.init.normal_(self.embed.weight, std=0.02)
        # GPT-2 residual scaling: n_layer additions into the stream keep its variance O(1).
        with torch.no_grad():
            for layer in self.layers:
                layer.mixer.out_proj.weight /= math.sqrt(cfg.n_layer)

    def _head(self, x: Tensor) -> Tensor:
        return F.linear(self.norm(x), self.embed.weight)

    def forward(self, ids: Tensor) -> Tensor:
        """ids (b, l) -> logits (b, l, vocab)."""
        x = self.embed(ids)
        for layer in self.layers:
            x = layer(x)
        return self._head(x)

    def init_state(self, batch: int) -> list[MambaState]:
        return [layer.mixer.init_state(batch) for layer in self.layers]

    def step(self, ids: Tensor, states: list[MambaState]) -> tuple[Tensor, list[MambaState]]:
        """ids (b,), one token -> logits (b, vocab), new states."""
        x = self.embed(ids)
        new_states = []
        for layer, state in zip(self.layers, states, strict=True):
            x, state = layer.step(x, state)
            new_states.append(state)
        return self._head(x), new_states

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())
