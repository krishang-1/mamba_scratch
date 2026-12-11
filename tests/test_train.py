import json
import math
import random

import numpy as np
import pytest
import torch

from mamba import MambaConfig, MambaLM, RunConfig
from mamba.baseline import TransformerLM
from mamba.config import TrainConfig, TransformerConfig
from mamba.data import IGNORE, SelectiveCopyTask, selective_copy_batch
from mamba.eval import evaluate
from mamba.train import lr_at, param_groups, train, upload_checkpoint

TASK = SelectiveCopyTask(seq_len=16, vocab=6, n_memorize=2)


def batches(split, i):
    return selective_copy_batch(TASK, 8, 0, split, i)


def tiny_cfg(**kw):
    base = dict(steps=6, batch_size=8, lr=3e-3, warmup_steps=2, log_every=1, eval_every=3, eval_batches=2, ckpt_every=3)
    return TrainConfig(**{**base, **kw})


def test_no_weight_decay_on_A_log_D_norms_and_biases():
    model = MambaLM(MambaConfig.tiny())
    decay, no_decay = param_groups(model, 0.1)
    in_decay = {id(p) for p in decay["params"]}
    for name, p in model.named_parameters():
        leaf = name.rsplit(".", 1)[-1]
        expect_decay = p.ndim >= 2 and leaf not in ("A_log", "D")
        assert (id(p) in in_decay) == expect_decay, name
    assert decay["weight_decay"] == 0.1 and no_decay["weight_decay"] == 0.0
    names = [n for n, p in model.named_parameters() if id(p) not in in_decay]
    assert any(n.endswith("A_log") for n in names) and any(n.endswith("D") for n in names)
    assert any("norm" in n for n in names) and any(n.endswith("bias") for n in names)
    assert len(decay["params"]) + len(no_decay["params"]) == len(list(model.parameters()))


def test_lr_schedule_shape():
    cfg = TrainConfig(steps=100, lr=1.0, warmup_steps=10, min_lr_frac=0.1)
    assert lr_at(0, cfg) == pytest.approx(0.1) and lr_at(9, cfg) == pytest.approx(1.0)
    assert lr_at(10, cfg) == pytest.approx(1.0)
    assert lr_at(100, cfg) == pytest.approx(0.1)
    assert lr_at(55, cfg) == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.5)))
    assert all(lr_at(i, cfg) >= lr_at(i + 1, cfg) for i in range(10, 99))      # monotone decay after warmup


def run_to(tmp_path, name, stop_at=None, resume=False, model_seed=0):
    torch.manual_seed(model_seed)
    model = MambaLM(MambaConfig.tiny(vocab_size=6, d_model=16))
    train(model, batches, tiny_cfg(), RunConfig(name=name, out_dir=str(tmp_path)), stop_at=stop_at, resume=resume)
    return model


def test_stop_and_resume_equals_uninterrupted(tmp_path):
    full = run_to(tmp_path, "full")
    run_to(tmp_path, "split", stop_at=3)
    resumed = run_to(tmp_path, "split", resume=True)
    for (n, a), (_, b) in zip(full.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(a, b), n
    rows = [json.loads(l) for l in (tmp_path / "split" / "metrics.jsonl").read_text().splitlines()]
    steps = [r["step"] for r in rows if "loss" in r]
    assert steps == sorted(steps) and steps[-1] == 6 and len(set(steps)) == len(steps)   # appended, no duplicates
    full_rows = [json.loads(l) for l in (tmp_path / "full" / "metrics.jsonl").read_text().splitlines()]
    assert [r["loss"] for r in full_rows if "loss" in r] == [r["loss"] for r in rows if "loss" in r]


def train_steps(tmp_path, name):
    rows = [json.loads(l) for l in (tmp_path / name / "metrics.jsonl").read_text().splitlines()]
    return [r["step"] for r in rows if "loss" in r]


def test_crash_between_checkpoints_does_not_duplicate_log_rows(tmp_path):
    """Killed at step 5 with the last checkpoint at step 3 (ckpt_every=3): steps 4 and 5 are redone and must be logged once."""
    full = run_to(tmp_path, "full")
    run_to(tmp_path, "crash", stop_at=5)
    resumed = run_to(tmp_path, "crash", resume=True)
    assert train_steps(tmp_path, "crash") == [1, 2, 3, 4, 5, 6]
    for (n, a), (_, b) in zip(full.state_dict().items(), resumed.state_dict().items()):
        assert torch.equal(a, b), n                     # the redone steps reproduce the uninterrupted run exactly
    rows = [json.loads(l) for l in (tmp_path / "crash" / "metrics.jsonl").read_text().splitlines()]
    walls = [r["wall_s"] for r in rows]
    assert walls == sorted(walls)                       # wall_s keeps counting across the resume


def test_run_killed_before_its_first_checkpoint_can_restart(tmp_path):
    run_to(tmp_path, "early", stop_at=2)               # ckpt_every=3: nothing saved except at stop? no ckpt at step 2
    (tmp_path / "early" / "ckpt.pt").unlink(missing_ok=True)
    run_to(tmp_path, "early", resume=True)
    assert train_steps(tmp_path, "early") == [1, 2, 3, 4, 5, 6]


def test_resuming_a_finished_run_returns_its_final_metrics(tmp_path):
    run_to(tmp_path, "done")
    torch.manual_seed(0)
    model = MambaLM(MambaConfig.tiny(vocab_size=6, d_model=16))
    out = train(model, batches, tiny_cfg(), RunConfig(name="done", out_dir=str(tmp_path)), resume=True)
    assert "loss" in out and train_steps(tmp_path, "done") == [1, 2, 3, 4, 5, 6]


def test_different_training_gives_different_weights(tmp_path):
    """Sanity for the equality tests above: they are only meaningful if training changes the outcome."""
    a = run_to(tmp_path, "a")
    b = run_to(tmp_path, "b", model_seed=1)
    assert not torch.equal(a.embed.weight, b.embed.weight)


def test_training_does_not_overwrite_an_existing_run(tmp_path):
    run_to(tmp_path, "x")
    with pytest.raises(FileExistsError):
        run_to(tmp_path, "x")


def test_clipping_is_called_with_the_configured_norm(tmp_path, monkeypatch):
    """AdamW normalises update sizes, so clipping is nearly invisible in the weights; check the call itself."""
    seen = []
    real = torch.nn.utils.clip_grad_norm_
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", lambda params, max_norm, *a, **k: (seen.append(max_norm), real(params, max_norm, *a, **k))[1])
    model = MambaLM(MambaConfig.tiny(vocab_size=6))
    train(model, batches, tiny_cfg(steps=2, grad_clip=0.37, eval_every=2, ckpt_every=2), RunConfig(name="c2", out_dir=str(tmp_path)))
    assert seen == [0.37, 0.37]


def test_rng_state_survives_a_checkpoint(tmp_path):
    from mamba.train import load_checkpoint, save_checkpoint
    model = MambaLM(MambaConfig.tiny(vocab_size=6))
    opt = torch.optim.AdamW(model.parameters())
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    torch.manual_seed(11)
    save_checkpoint(tmp_path / "c.pt", model, opt, scaler, 5)
    expect = (torch.rand(3), np.random.rand(2), random.random())
    torch.manual_seed(99)
    assert load_checkpoint(tmp_path / "c.pt", model, opt, scaler) == 5
    got = (torch.rand(3), np.random.rand(2), random.random())
    assert torch.equal(expect[0], got[0]) and (expect[1] == got[1]).all() and expect[2] == got[2]


def test_evaluate_counts_only_target_positions():
    class Uniform(torch.nn.Module):
        def forward(self, x):
            return torch.zeros(*x.shape, 6)

    model = Uniform()
    out = evaluate(model, lambda i: batches("eval", i), 2)
    assert out["n_target_tokens"] == 2 * 8 * TASK.n_memorize
    assert out["loss"] == pytest.approx(math.log(6))          # uniform logits
    assert 0 <= out["token_acc"] <= 1

    x, y = batches("eval", 0)
    class Cheat(torch.nn.Module):
        def forward(self, xx):
            lg = torch.full((*xx.shape, 6), -10.0)
            t = y.clamp(min=0)
            lg.scatter_(-1, t.unsqueeze(-1), 10.0)
            return lg

    out = evaluate(Cheat(), lambda i: (x, y), 1)
    assert out["token_acc"] == 1.0 and out["seq_acc"] == 1.0 and out["loss"] < 1e-3


def test_seq_acc_needs_every_target_right():
    x, y = batches("eval", 0)
    first = (y != IGNORE).float().argmax(1)                         # first target position of each row
    class HalfRight(torch.nn.Module):
        """Right at each row's first target only."""
        def forward(self, xx):
            lg = torch.full((*xx.shape, 6), -10.0)
            lg[..., 0] = 10.0                                         # wrong almost everywhere
            rows = torch.arange(xx.shape[0])
            lg[rows, first] = -10.0
            lg[rows, first, y[rows, first]] = 10.0
            return lg

    out = evaluate(HalfRight(), lambda i: (x, y), 1)
    right_by_chance = ((y == 0) & (y != IGNORE)).sum().item()
    assert out["token_acc"] == pytest.approx((x.shape[0] + right_by_chance - ((y[torch.arange(x.shape[0]), first] == 0)).sum().item()) / (y != IGNORE).sum().item())
    assert out["seq_acc"] < 0.5                                       # one right target of two is not a right sequence


def test_baseline_trains_in_the_same_loop(tmp_path):
    model = TransformerLM(TransformerConfig.tiny(vocab_size=6))
    out = train(model, batches, tiny_cfg(steps=3, eval_every=3, ckpt_every=3), RunConfig(name="tf", out_dir=str(tmp_path)))
    assert math.isfinite(out["loss"])


def test_upload_is_off_without_a_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    with pytest.raises(RuntimeError, match="HF_TOKEN"):
        upload_checkpoint("nothing.pt", "user/repo")
