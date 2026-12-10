"""Evaluation on batches with targets (-100 = no target)."""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .data import IGNORE


@torch.no_grad()
def evaluate(model: nn.Module, batch_at: Callable[[int], tuple[Tensor, Tensor]], n_batches: int, device: str = "cpu",
             amp: bool = False) -> dict:
    """Mean loss and accuracy over target tokens; seq_acc = fraction of sequences with every target right."""
    model.eval()
    loss_sum = tok_right = tok_n = seq_right = seq_n = 0
    for i in range(n_batches):
        x, y = (t.to(device) for t in batch_at(i))
        with torch.autocast(device.split(":")[0], dtype=torch.float16, enabled=amp and device.startswith("cuda")):
            logits = model(x)
        logits = logits.float()
        mask = y != IGNORE
        loss_sum += F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=IGNORE, reduction="sum").item()
        right = (logits.argmax(-1) == y) & mask
        tok_right += right.sum().item()
        tok_n += mask.sum().item()
        seq_right += ((right | ~mask).all(1)).sum().item()
        seq_n += x.shape[0]
    return {"loss": loss_sum / max(tok_n, 1), "token_acc": tok_right / max(tok_n, 1), "seq_acc": seq_right / max(seq_n, 1),
            "n_target_tokens": tok_n}
