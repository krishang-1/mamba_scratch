"""MQARVariantTask (Amendment 20): the corners are the two existing formats draw for draw, and each switch changes exactly what it names."""
import itertools

import pytest
import torch

from mamba.data import IGNORE, MQARTask, MQARVariantTask, ZoologyMQARTask, mqar_batch, mqar_variant_batch, zoology_mqar_batch

KW = dict(seq_len=256, n_pairs=4, n_keys=16, n_values=16)


@pytest.mark.parametrize("split,index", [("train", 0), ("train", 7), ("eval", 3)])
def test_corners_are_the_two_formats(split, index):
    ours = mqar_batch(MQARTask(n_queries=2, **KW), 64, 0, split, index)
    zoo = zoology_mqar_batch(ZoologyMQARTask(**KW), 64, 0, split, index)
    v0 = mqar_variant_batch(MQARVariantTask(**KW), 64, 0, split, index)
    v1 = mqar_variant_batch(MQARVariantTask(all_queried=True, echo_value=True, power_law=True, **KW), 64, 0, split, index)
    assert all(torch.equal(a, b) for a, b in zip(ours, v0)) and all(torch.equal(a, b) for a, b in zip(zoo, v1))


CELLS = list(itertools.product([False, True], repeat=3))


@pytest.mark.parametrize("all_q,echo,power", CELLS)
def test_each_switch_does_what_it_names(all_q, echo, power):
    task = MQARVariantTask(all_queried=all_q, echo_value=echo, power_law=power, **KW)
    x, y = mqar_variant_batch(task, 256, 1, "train", 0)
    P, filler = 4, task.vocab - 1
    keys, vals = x[:, 0:2 * P:2], x[:, 1:2 * P:2]
    tgt = y != IGNORE
    assert (tgt.sum(1) == (4 if all_q else 2)).all()                                  # all_queried: number of queries
    assert not tgt[:, :2 * P].any()
    for i in range(x.shape[0]):
        pos = tgt[i].nonzero().flatten()
        for t in pos.tolist():
            k = x[i, t].item()
            j = (keys[i] == k).nonzero().flatten()
            assert len(j) == 1 and y[i, t] == vals[i, j[0]]                          # the target is the value of the queried key
            if echo:                                                                  # echo_value: the value follows in the input
                assert x[i, t + 1].item() == y[i, t].item()
            elif t + 1 < x.shape[1]:                                                  # else filler, or the next query key (uniform positions can be adjacent)
                assert x[i, t + 1].item() == filler or tgt[i, t + 1]
        assert len(set(x[i, pos].tolist())) == len(pos)                               # no pair queried twice
        rest = torch.ones(x.shape[1], dtype=torch.bool)
        rest[:2 * P] = False
        rest[pos] = False
        if echo:
            rest[pos + 1] = False
        assert (x[i, rest] == filler).all()                                           # nothing else in the sequence
    offs = (tgt.nonzero()[:, 1] - 2 * P)
    if echo or power:
        assert (offs % 2 == 0).all()                                                  # on the (key, value) slot grid
    else:
        assert (offs % 2 == 1).any()                                                  # uniform over every position
    frac_near = (offs < 24).float().mean().item()                                     # power_law: queries crowd near the context
    assert (frac_near > 0.5) if power else (frac_near < 0.25)


def test_mixed_cell_differs_from_both_corners():
    a = mqar_variant_batch(MQARVariantTask(all_queried=True, **KW), 8, 0, "train", 0)
    b = mqar_variant_batch(MQARVariantTask(**KW), 8, 0, "train", 0)
    assert not torch.equal(a[1], b[1])


def test_bad_sizes():
    with pytest.raises(ValueError):
        MQARVariantTask(seq_len=8, n_pairs=4)
    with pytest.raises(ValueError):
        MQARVariantTask(n_pairs=1)
