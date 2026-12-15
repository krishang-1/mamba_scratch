import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import run_health as rh


def rows(scales, losses=None):
    losses = losses or [0.5] * len(scales)
    return [{"step": 100 * (i + 1), "loss": l, "grad_norm": 1.0, "loss_scale": s} for i, (s, l) in enumerate(zip(scales, losses))]


def test_scale_never_below_one_is_healthy():
    h = rh.trace_health(rows([65536.0, 32768.0, 1.0, 2.0]))     # exactly 1.0 is still allowed
    assert h["min_loss_scale"] == 1.0 and h["first_step_scale_below_1"] is None
    assert not rh.numerically_failed(True, h["min_loss_scale"])


def test_scale_below_one_at_any_point_fails_even_if_it_recovers():
    h = rh.trace_health(rows([65536.0, 0.5, 1024.0, 65536.0]))
    assert h["first_step_scale_below_1"] == 200 and h["min_loss_scale"] == 0.5
    assert rh.numerically_failed(True, h["min_loss_scale"])


def test_nonfinite_parameters_fail_even_with_a_fine_scale():
    assert rh.numerically_failed(False, 65536.0)
    assert not rh.numerically_failed(None, 65536.0)           # unknown parameters: only the scale rule applies
    assert rh.numerically_failed(None, 1e-9)


def test_nonfinite_logged_loss_is_counted_and_located():
    h = rh.trace_health(rows([1.0, 1.0, 1.0], losses=[0.5, float("nan"), float("inf")]))
    assert h["nonfinite_logged_points"] == 2 and h["first_nonfinite_step"] == 200 and not math.isfinite(h["last_train_loss"])


def test_reasons_name_each_failure():
    assert rh.reasons({"params_all_finite": False, "min_loss_scale": 0.0}) == ["non-finite parameters", "loss scale fell to 0"]
    assert rh.reasons({"params_all_finite": True, "min_loss_scale": 2048.0}) == []


def test_main_end_to_end(tmp_path):
    for name, scales in (("good", [65536.0, 131072.0]), ("bad", [65536.0, 1e-9])):
        d = tmp_path / "runs" / name
        d.mkdir(parents=True)
        (d / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in rows(scales)))
        (d / "summary.json").write_text(json.dumps({"token_acc": 1.0, "seq_acc": 1.0, "script_seconds": 1.0, "steps": 200}))
    out = rh.main(tmp_path / "runs", tmp_path / "h.json")
    assert out["good"]["numerically_failed"] is False and out["bad"]["numerically_failed"] is True
    assert json.loads((tmp_path / "h.json").read_text())["bad"]["failure_reasons"] == ["loss scale fell to 1e-09"]


def head_row(step, **tensors):
    return {"step": step, "fp16_headroom": {k: list(v) for k, v in tensors.items()}}


def test_headroom_takes_the_largest_fp16_fraction_and_reports_fp32_apart():
    h = rh.headroom([head_row(500, **{"a.in_proj": ("float16", 0.20), "a.out_proj.input": ("float32", 1.3)}),
                     head_row(1000, **{"a.in_proj": ("float16", 0.31), "logits": ("float16", 0.01)})])
    assert (h["max_fp16_fraction"], h["max_fp16_tensor"], h["max_fp16_step"]) == (0.31, "a.in_proj", 1000)
    assert (h["max_fp32_fraction_of_fp16_limit"], h["max_fp32_tensor"]) == (1.3, "a.out_proj.input")
    assert h["headroom_flag"] is False                         # a big fp32 value is information, not the fp16 flag


def test_headroom_flag_is_strictly_above_one_half_and_is_not_a_failure():
    assert rh.headroom([head_row(500, x=("float16", 0.5))])["headroom_flag"] is False
    assert rh.headroom([head_row(500, x=("float16", 0.5001))])["headroom_flag"] is True
    h = rh.trace_health(rows([65536.0]) + [head_row(500, x=("float16", 0.9))])
    assert h["headroom_flag"] and not rh.numerically_failed(True, h["min_loss_scale"])


def test_no_headroom_rows_gives_no_flag_and_a_stop_row_is_located():
    h = rh.trace_health(rows([65536.0, 0.25]) + [{"step": 300, "loss": float("nan"), "grad_norm": float("nan"), "loss_scale": 0.25, "stopped_loss_scale_below_1": 1}])
    assert h["headroom_tensors_logged"] == 0 and h["headroom_flag"] is False and h["stopped_at_step"] == 300
