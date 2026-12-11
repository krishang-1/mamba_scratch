import numpy as np
import pytest
import torch

from mamba.data import (IGNORE, InductionTask, MQARTask, SelectiveCopyTask, TextTask, induction_batch, mqar_batch,
                        selective_copy_batch, solve_induction, solve_mqar, solve_selective_copy, text_batch,
                        text_to_ids, train_bpe)

SC, IH, MQ = SelectiveCopyTask(seq_len=64, n_memorize=8), InductionTask(seq_len=64), MQARTask()


@pytest.mark.parametrize("make,solve,task", [(selective_copy_batch, solve_selective_copy, SC),
                                             (induction_batch, solve_induction, IH), (mqar_batch, solve_mqar, MQ)])
def test_hand_written_solver_scores_100_percent(make, solve, task):
    x, y = make(task, 200, 0, "train", 0)
    assert torch.equal(solve(x, task), y)
    assert (y != IGNORE).any(dim=1).all()                       # every example has at least one target


@pytest.mark.parametrize("make,task", [(selective_copy_batch, SC), (induction_batch, IH), (mqar_batch, MQ)])
def test_batches_are_deterministic_and_splits_differ(make, task):
    a, _ = make(task, 32, 3, "train", 7)
    b, _ = make(task, 32, 3, "train", 7)
    c, _ = make(task, 32, 3, "eval", 7)
    d, _ = make(task, 32, 3, "train", 8)
    assert torch.equal(a, b) and not torch.equal(a, c) and not torch.equal(a, d)


@pytest.mark.parametrize("make,task", [(selective_copy_batch, SC), (induction_batch, IH), (mqar_batch, MQ)])
def test_train_and_eval_examples_do_not_overlap(make, task):
    seen = set()
    for i in range(20):
        seen.update(map(bytes, make(task, 64, 0, "train", i)[0].numpy()))
    for i in range(20):
        assert not seen & set(map(bytes, make(task, 64, 0, "eval", i)[0].numpy()))


def test_selective_copy_format():
    x, y = selective_copy_batch(SC, 50, 0, "train", 0)
    body = SC.seq_len - SC.n_memorize
    assert ((x[:, body:] == 1).all()) and ((y[:, :body] == IGNORE).all())
    assert ((x[:, :body] >= 2).sum(1) == SC.n_memorize).all()   # exactly M data tokens, the rest is noise
    # positions are random: the first data token is not always at the same place
    assert len({int((x[i] >= 2).nonzero()[0]) for i in range(50)}) > 5
    # the answer is not at any fixed offset: no constant shift of the body reproduces the targets in most rows
    for shift in range(1, 20):
        same = (x[:, body - shift: body - shift + SC.n_memorize] == y[:, body:]).all(1).float().mean()
        assert same < 0.1


def test_induction_targets_are_not_trivially_predictable():
    x, y = induction_batch(IH, 500, 0, "train", 0)
    special = IH.vocab - 1
    assert ((x == special).sum(1) == 2).all()                   # the special token occurs exactly twice
    t = y[:, -1]
    assert ((t >= 0) & (t < special)).all()
    assert (t == x[:, -2]).float().mean() < 0.3                 # not "copy the previous token"
    counts = torch.bincount(t, minlength=special).float()
    assert counts.min() > 0 and counts.max() / counts.min() < 3  # roughly uniform answers


def test_mqar_keys_are_unique_and_values_follow_their_keys():
    x, y = mqar_batch(MQ, 100, 0, "train", 0)
    for i in range(100):
        keys = x[i, 0:2 * MQ.n_pairs:2]
        assert len(set(keys.tolist())) == MQ.n_pairs
        assert ((x[i, 1:2 * MQ.n_pairs:2] >= MQ.n_keys)).all()
    assert ((y != IGNORE).sum(1) == MQ.n_queries).all()


def test_text_windows_stay_inside_their_split():
    ids = np.random.default_rng(0).integers(0, 256, size=4000)        # aperiodic, so a window's content locates it
    task = TextTask(seq_len=32, val_fraction=0.2)
    cut = int(len(ids) * 0.8)
    train_part, eval_part = ids[:cut].tobytes(), ids[cut:].tobytes()
    for i in range(10):
        for split, part in (("train", train_part), ("eval", eval_part)):
            x, y = text_batch(ids, task, 16, 0, split, i)
            assert torch.equal(x[:, 1:], y[:, :-1])                     # targets are inputs shifted by one
            for row in range(16):
                window = np.concatenate([x[row].numpy(), y[row, -1:].numpy()]).astype(ids.dtype).tobytes()
                assert window in part, f"{split} window leaks outside its part"
                other = eval_part if split == "train" else train_part
                assert window not in other


def test_text_too_short_is_an_error():
    with pytest.raises(ValueError):
        text_batch(text_to_ids("abc"), TextTask(seq_len=32), 1, 0, "train", 0)


def test_bpe_roundtrip():
    pytest.importorskip("tokenizers")
    texts = ["once upon a time there was a little cat"] * 50 + ["the dog ran fast"] * 50
    tok = train_bpe(texts, 300)
    s = "the little cat ran"
    assert tok.decode(tok.encode(s).ids) == s
    assert tok.get_vocab_size() <= 300


@pytest.mark.parametrize("bad", [dict(seq_len=10, n_memorize=8), dict(vocab=2)])
def test_bad_task_configs_raise(bad):
    with pytest.raises(ValueError):
        SelectiveCopyTask(**bad)
