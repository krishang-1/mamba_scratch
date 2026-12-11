"""Evaluation on batches with targets (-100 = no target)."""
from __future__ import annotations

import math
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


def wilson_interval(right: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a proportion right/n (behaves at 0 and 1, unlike the normal interval)."""
    p = right / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def eval_lengths(model: nn.Module, make_task: Callable[[int], Callable[[int, int], tuple[Tensor, Tensor]]], lengths, n_min: int = 1000,
                 device: str = "cpu", amp: bool = False, token_budget: int = 2 ** 18, max_batch: int = 64) -> dict:
    """Accuracy at several sequence lengths. make_task(L) returns batch_at(batch_size, index) -> (x, y) with x of length L; every model
    evaluated with the same (L, token_budget, max_batch) sees identical sequences. At least n_min sequences per length (a whole number of
    batches, recorded as n_seq). Out-of-memory halves the batch and retries; the batch size used is recorded."""
    out = {}
    for L in lengths:
        bs, batch_at = max(1, min(max_batch, token_budget // L)), make_task(L)
        while True:
            nb = -(-n_min // bs)
            try:
                r = evaluate(model, lambda i: batch_at(bs, i), nb, device, amp)
                break
            except torch.cuda.OutOfMemoryError:
                if bs == 1:
                    raise
                torch.cuda.empty_cache()
                bs //= 2
        n = bs * nb
        right = round(r["seq_acc"] * n)
        out[L] = {**r, "n_seq": n, "batch": bs, "seq_acc_interval": wilson_interval(right, n),
                  "token_acc_interval": wilson_interval(round(r["token_acc"] * r["n_target_tokens"]), r["n_target_tokens"])}
    return out
