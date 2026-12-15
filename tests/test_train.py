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


# --- B14: GradScaler writes NaN when the loss scale is tiny; train() must stop first -----------------------------------------------------------------------

class CpuScaler(torch.amp.GradScaler):
    """GradScaler that is switched on for the CPU (train() enables it only on cuda) and starts at a chosen scale."""
    init = 65536.0

    def __init__(self, device, enabled=True):
        super().__init__("cpu", enabled=True, init_scale=CpuScaler.init, growth_interval=10**9)


class Overflowing(torch.nn.Module):
    """Wraps a model; its logits are inf for the first n_bad forward calls (a persistent fp16 overflow), finite afterwards."""

    def __init__(self, model, n_bad):
        super().__init__()
        self.model, self.n_bad, self.calls = model, n_bad, 0

    def forward(self, x):
        out = self.model(x)
        self.calls += 1
        return out * float("inf") if self.calls <= self.n_bad else out


def finite_params(model):
    return all(torch.isfinite(p).all() for p in model.parameters())


def test_torch_gradscaler_writes_nan_at_a_tiny_scale_which_is_why_train_stops(monkeypatch):
    """The fact the stop rule rests on, with no train() involved: at scale 1e-40, 1/scale is inf, the zero scaled gradients are not 'non-finite' when
    GradScaler looks, found_inf stays 0, and 0 * inf = NaN reaches the optimizer, which steps."""
    model = MambaLM(MambaConfig.tiny(vocab_size=6))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cpu", enabled=True, init_scale=1e-40)
    x, y = batches("train", 0)
    scaler.scale(torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=IGNORE)).backward()
    scaler.unscale_(opt)
    assert scaler._per_optimizer_states[id(opt)]["found_inf_per_device"][torch.device("cpu")].item() == 0.0
    scaler.step(opt)
    assert not finite_params(model)


def test_training_stops_with_finite_weights_when_the_loss_scale_is_tiny(tmp_path, monkeypatch):
    CpuScaler.init = 1e-40
    monkeypatch.setattr(torch.amp, "GradScaler", CpuScaler)
    model = MambaLM(MambaConfig.tiny(vocab_size=6))
    final = train(model, batches, tiny_cfg(steps=20), RunConfig(name="tiny_scale", out_dir=str(tmp_path)))
    assert final["stopped_loss_scale_below_1_at_step"] == 0
    assert finite_params(model)                                                   # without the stop, step 0 writes NaN into every weight
    rows = [json.loads(l) for l in (tmp_path / "tiny_scale" / "metrics.jsonl").read_text().splitlines()]
    assert min(r["loss_scale"] for r in rows if "loss_scale" in r) < 1.0           # the health rule sees it


def test_persistent_overflow_then_a_finite_step_does_not_reach_nan_weights(tmp_path, monkeypatch):
    """The chain seen in Job I: the forward overflows for many steps (scale halves each time, weights untouched), then one forward is finite."""
    CpuScaler.init = 65536.0
    monkeypatch.setattr(torch.amp, "GradScaler", CpuScaler)
    model = Overflowing(MambaLM(MambaConfig.tiny(vocab_size=6)), n_bad=200)
    final = train(model, batches, tiny_cfg(steps=260, eval_every=260, ckpt_every=260), RunConfig(name="chain", out_dir=str(tmp_path)))
    assert finite_params(model)
    assert final["stopped_loss_scale_below_1_at_step"] <= 200                      # stopped long before the overflow ended; without the stop all 260 steps run
    assert model.calls < 200 + 5


def test_a_healthy_run_is_not_stopped(tmp_path, monkeypatch):
    CpuScaler.init = 65536.0
    monkeypatch.setattr(torch.amp, "GradScaler", CpuScaler)
    model = MambaLM(MambaConfig.tiny(vocab_size=6))
    final = train(model, batches, tiny_cfg(steps=120, eval_every=120, ckpt_every=120), RunConfig(name="healthy", out_dir=str(tmp_path)))
    assert "stopped_loss_scale_below_1_at_step" not in final and finite_params(model)


# --- headroom probe (EXPERIMENTS.md Amendment 4) -----------------------------------------------------------------------------------------------------

def test_headroom_probe_records_fp16_tensors_and_the_out_proj_input():
    from mamba.train import FP16_MAX, HeadroomProbe
    model = MambaLM(MambaConfig.tiny(vocab_size=6))
    probe = HeadroomProbe(model)
    x, _ = batches("train", 0)
    probe.start()
    with torch.autocast("cpu", dtype=torch.float16):
        logits = model(x)
    rec = probe.finish(logits)
    assert rec["layers.0.mixer.in_proj"][0] == "float16" and rec["layers.0.mixer.conv1d"][0] == "float16" and rec["logits"][0] == "float16"
    assert rec["layers.0.mixer.out_proj.input"][0] == "float32" and rec["layers.0.mixer.ssm"][0] == "float32"        # the B14 fix keeps these in fp32
    for name, (dtype, frac) in rec.items():
        assert frac >= 0.0 and math.isfinite(frac), name
    assert rec["logits"][1] == pytest.approx(float(logits.detach().float().abs().max()) / FP16_MAX)
    with torch.autocast("cpu", dtype=torch.float16):
        model(x)                                                    # inactive again: nothing is collected
    assert probe._seen == []


def test_headroom_probe_sees_a_value_above_the_fp16_limit():
    from mamba.train import FP16_MAX, HeadroomProbe
    model = MambaLM(MambaConfig.tiny(vocab_size=6))
    with torch.no_grad():
        model.layers[0].mixer.ssm.D.fill_(3e5)                      # y becomes about 3e5 x the input: above the fp16 maximum in fp32
    probe = HeadroomProbe(model)
    x, _ = batches("train", 0)
    probe.start()
    with torch.autocast("cpu", dtype=torch.float16):
        logits = model(x)
    rec = probe.finish(logits)
    assert rec["layers.0.mixer.out_proj.input"][1] > 1.0 and rec["layers.0.mixer.out_proj.input"][0] == "float32"


def test_probing_does_not_change_training(tmp_path):
    def final_weights(name, every):
        torch.manual_seed(0)
        model = MambaLM(MambaConfig.tiny(vocab_size=6))
        train(model, batches, tiny_cfg(steps=6, headroom_every=every), RunConfig(name=name, out_dir=str(tmp_path)))
        return model.state_dict()
    a, b = final_weights("probe_off", 0), final_weights("probe_on", 2)
    assert all(torch.equal(a[k], b[k]) for k in a)
    rows = [json.loads(l) for l in (tmp_path / "probe_on" / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if "fp16_headroom" in r] == [1, 3, 5]
    assert not any("fp16_headroom" in json.loads(l) for l in (tmp_path / "probe_off" / "metrics.jsonl").read_text().splitlines())


def test_a_resumed_run_with_a_tiny_scale_in_its_checkpoint_stops_at_once(tmp_path, monkeypatch):
    """The check also runs on entry: a checkpoint saved at step 3 (not a multiple of the check interval) with a collapsed scale must not take another step."""
    CpuScaler.init = 65536.0
    monkeypatch.setattr(torch.amp, "GradScaler", CpuScaler)
    model = MambaLM(MambaConfig.tiny(vocab_size=6))
    train(model, batches, tiny_cfg(steps=6, ckpt_every=3), RunConfig(name="resume_tiny", out_dir=str(tmp_path)), stop_at=3)
    ck = torch.load(tmp_path / "resume_tiny" / "ckpt.pt", map_location="cpu", weights_only=False)
    ck["scaler"]["scale"] = 1e-40
    torch.save(ck, tmp_path / "resume_tiny" / "ckpt.pt")
    before = {k: v.clone() for k, v in model.state_dict().items()}
    model2 = MambaLM(MambaConfig.tiny(vocab_size=6))
    final = train(model2, batches, tiny_cfg(steps=6, ckpt_every=3), RunConfig(name="resume_tiny", out_dir=str(tmp_path)), resume=True)
    assert final["stopped_loss_scale_below_1_at_step"] == 3 and finite_params(model2)
    assert all(torch.equal(before[k], v) for k, v in model2.state_dict().items())          # no step was taken


def test_headroom_uses_the_absolute_value_and_keeps_the_largest_of_repeated_names():
    from mamba.train import FP16_MAX, HeadroomProbe
    probe = HeadroomProbe(MambaLM(MambaConfig.tiny(vocab_size=6)))
    probe.start()
    probe._add("t", torch.tensor([1.0, -4000.0]))               # the largest |value| is negative
    probe._add("t", torch.tensor([2.0]))                        # same name called again: the larger fraction is kept
    out = probe.finish(torch.zeros(2, 2))
    assert out["t"][1] == pytest.approx(4000.0 / FP16_MAX)
