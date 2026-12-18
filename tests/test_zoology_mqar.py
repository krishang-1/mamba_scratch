"""The Zoology-format MQAR task (mamba/data.py): every pair queried once, query key followed by its value, targets only at query keys."""
import numpy as np
import pytest
import torch

from mamba.data import IGNORE, MQARTask, ZoologyMQARTask, mqar_batch, zoology_mqar_batch


def test_every_pair_is_queried_once_and_each_target_is_the_context_value():
    t = ZoologyMQARTask(seq_len=64, n_pairs=6, n_keys=16, n_values=16)
    x, y = zoology_mqar_batch(t, 32, seed=0, split="train", index=3)
    assert x.shape == y.shape == (32, 64) and x.dtype == torch.int64
    for i in range(32):
        ctx = {int(x[i, 2 * j]): int(x[i, 2 * j + 1]) for j in range(6)}
        assert len(ctx) == 6 and all(k < 16 <= v < 32 for k, v in ctx.items())
        q = (y[i] != IGNORE).nonzero().flatten().tolist()
        assert len(q) == 6 and all(p >= 12 and (p - 12) % 2 == 0 for p in q)             # query keys at even offsets after the context
        assert sorted(int(x[i, p]) for p in q) == sorted(ctx)                              # every key queried exactly once
        for p in q:
            assert int(y[i, p]) == ctx[int(x[i, p])] == int(x[i, p + 1])                    # target = context value, and the value follows in the input
        rest = [p for p in range(12, 64) if p not in q and p - 1 not in q]
        assert all(int(x[i, p]) == t.vocab - 1 for p in rest)                              # filler elsewhere


def test_deterministic_per_seed_split_and_index():
    t = ZoologyMQARTask()
    a, b = zoology_mqar_batch(t, 8, 1, "train", 0), zoology_mqar_batch(t, 8, 1, "train", 0)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    assert not torch.equal(a[0], zoology_mqar_batch(t, 8, 1, "eval", 0)[0])


def test_query_positions_prefer_slots_near_the_context():
    t = ZoologyMQARTask(seq_len=256, n_pairs=4, n_keys=16, n_values=16)
    _, y = zoology_mqar_batch(t, 512, 0, "train", 0)
    pos = (y != IGNORE).nonzero()[:, 1].float()
    first_half = ((pos - 8) < (256 - 8) / 2).float().mean().item()
    assert first_half > 0.6                       # uniform placement would give about 0.5


def test_differs_from_the_existing_format_and_validates_sizes():
    x, y = mqar_batch(MQARTask(seq_len=64, n_pairs=4, n_queries=2, n_keys=16, n_values=16), 4, 0, "train", 0)
    assert ((y != IGNORE).sum(1) == 2).all()      # ours: pairs / 2 queries, no value after the query key
    with pytest.raises(ValueError):
        ZoologyMQARTask(seq_len=15, n_pairs=4)
    with pytest.raises(ValueError):
        ZoologyMQARTask(n_pairs=20, n_keys=16)
