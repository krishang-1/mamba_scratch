import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import diagnose_fp16 as dg
from mamba import MambaConfig, MambaLM


def small(scan="fast"):
    torch.manual_seed(0)
    return MambaLM(MambaConfig(d_model=16, n_layer=2, vocab_size=16, scan=scan))


def one_step(model, probe, ids):
    probe.begin(True)
    logits = model(ids)
    probe.track("logits", logits)
    logits.float().logsumexp(-1).mean().backward()
    return probe.flush()


def test_probe_sees_finite_values_and_names_scan_tensors():
    m = small()
    r = one_step(m, dg.Probe(m), torch.randint(0, 16, (2, 24)))
    names = [n for n, *_ in r["fwd"]]
    assert "layers.0.mixer.ssm.scan_out.y" in names and "logits" in names and "layers.1.mixer.in_proj" in names
    assert dg.first_nonfinite(r["fwd"]) is None and dg.first_nonfinite(r["bwd"]) is None
    assert any(n == "layers.0.mixer.ssm.scan_out.y.grad" for n, *_ in r["bwd"])
    mx = dict((n, mv) for n, d, c, mv in r["fwd"])
    assert mx["logits"] > 0 and r["fwd"][0][1] == "float32"


def test_first_nonfinite_in_forward_is_the_earliest_module_in_call_order():
    m = small()
    probe = dg.Probe(m)
    orig = m.layers[1].mixer.in_proj.forward
    m.layers[1].mixer.in_proj.forward = lambda x: orig(x) * float("inf")
    r = one_step(m, probe, torch.randint(0, 16, (2, 24)))
    n, d, c, mv = dg.first_nonfinite(r["fwd"])
    assert n == "layers.1.mixer.in_proj" and c > 0
    assert [e[0] for e in r["fwd"] if e[2] == 0][0] == "embed"              # modules before it are clean


def test_nonfinite_gradient_is_located_in_backward_order():
    class NanGrad(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x):
            return x.clone()

        @staticmethod
        def backward(ctx, g):
            return g * float("nan")

    m = small()
    probe = dg.Probe(m)
    orig = m.layers[0].norm.forward
    m.layers[0].norm.forward = lambda x: NanGrad.apply(orig(x))
    r = one_step(m, probe, torch.randint(0, 16, (2, 24)))
    assert dg.first_nonfinite(r["fwd"]) is None                              # forward is clean
    assert dg.first_nonfinite(r["bwd"])[0] == "embed.grad"                   # the gradient of embed's output is the first NaN to arrive in backward
    assert dg.first_nonfinite([e for e in r["bwd"] if e[0].startswith("layers.0.norm")]) is None   # the norm's own output gradient is still clean


def test_probe_does_not_change_values():
    ids = torch.randint(0, 16, (2, 24))
    a, b = small(), small()
    dg.Probe(b).begin(True)
    assert torch.equal(a(ids), b(ids))


def test_run_cpu_smoke(tmp_path):
    a = dg.parser().parse_args(["--scan", "fast", "--device", "cpu", "--amp", "0", "--out", str(tmp_path), "--from-step", "2", "--max-steps", "6",
                                "--ckpt-every", "3"])
    rep = dg.run(a)
    assert rep["status"] == "max_steps" and rep["steps_done"] == 6 and rep["skipped_steps_total"] == 0
    assert (tmp_path / "ckpt_00003.pt").exists() and (tmp_path / "ckpt_00006.pt").exists() and (tmp_path / "report.json").exists()


def test_streak_stops_the_run_and_reports_the_first_skipped_step(tmp_path, monkeypatch):
    orig = dg.loss_fn
    monkeypatch.setattr(dg, "loss_fn", lambda lg, y: orig(lg, y) * float("inf"))        # every step overflows -> the scaler skips every step
    a = dg.parser().parse_args(["--scan", "fast", "--device", "cpu", "--amp", "1", "--out", str(tmp_path), "--from-step", "0", "--max-steps", "50",
                                "--streak", "5", "--ckpt-every", "1000"])
    rep = dg.run(a)
    assert rep["status"] == "streak" and rep["steps_done"] == 5 and rep["skipped_steps_total"] == 5 and rep["first_skipped_step"] == 1
    assert rep["first_skipped_event"]["first_fwd_nonfinite"][0][0] == "loss"           # forward modules are finite, the loss is the first non-finite tensor
    assert any(e["tag"] == "forward" and e["fp32_forward_nonfinite"] == [] for e in rep["event_replays"])


def test_stat_counts_nonfinite_and_reports_the_largest_finite_value():
    p = dg.Probe(small())
    s = p._stat(torch.tensor([1.0, -7.5, float("inf"), float("nan"), 3.0]))
    assert s.tolist() == [2.0, 7.5]
    assert p._stat(torch.tensor([0.5, -2.0], dtype=torch.float16)).tolist() == [0.0, 2.0]
