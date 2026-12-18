"""Amendment 16: the candidate rule of scripts/tune_kernel.py and the launch-parameter override of mamba/ssm_triton.py (both pure Python, CPU)."""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import tune_kernel as tk
from mamba.ssm_triton import _launch_params


def test_default_launch_rule_is_the_amendment_16_choice_without_the_variables(monkeypatch):
    """Job p chose BD=64, WARPS16=4 (Amendment 16); without the variables the default must equal that override exactly (what the T4 tests ran)."""
    monkeypatch.delenv("MAMBA_KERNEL_BD", raising=False)
    monkeypatch.delenv("MAMBA_KERNEL_WARPS16", raising=False)
    ns = (1, 4, 16, 32, 64, 100, 256)
    default = [_launch_params(n) for n in ns]
    assert default == [(64, 2, 1), (64, 4, 1), (64, 16, 4), (64, 32, 8), (64, 64, 8), (64, 128, 8), (64, 256, 8)]
    monkeypatch.setenv("MAMBA_KERNEL_BD", "64")
    monkeypatch.setenv("MAMBA_KERNEL_WARPS16", "4")
    assert [_launch_params(n) for n in ns] == default


def test_override_sets_bd_and_scales_warps_with_the_state_width(monkeypatch):
    monkeypatch.setenv("MAMBA_KERNEL_BD", "32")
    monkeypatch.setenv("MAMBA_KERNEL_WARPS16", "2")
    assert [_launch_params(n) for n in (1, 8, 16, 32, 64, 256)] == [(32, 2, 1), (32, 8, 1), (32, 16, 2), (32, 32, 4), (32, 64, 8), (32, 256, 8)]


def test_candidates_need_the_margin_at_every_shape_and_are_ordered_by_geometric_mean():
    t = {"default": {"E1": 1.0, "E5": 1.0},
         "32x1": {"E1": 0.90, "E5": 0.80},        # faster at both: ratio product 0.72
         "64x2": {"E1": 0.70, "E5": 0.94},        # faster at both: 0.658, best
         "8x1": {"E1": 0.50, "E5": 0.96},         # E5 only 4% faster: not a candidate
         "16x2": {"E1": 0.80, "E5": 1.20},        # slower at E5
         "16x4": {"E1": 0.80}}                    # E5 failed: missing, not a candidate
    assert tk.candidates(t) == ["64x2", "32x1"]


def test_at_most_three_candidates_and_exactly_5_percent_counts():
    t = {"default": {"E1": 1.0, "E5": 1.0}, **{f"{b}x1": {"E1": 0.95, "E5": 0.95 - b / 1000} for b in (8, 16, 32, 64)}}
    assert tk.candidates(t) == ["64x1", "32x1", "16x1"]
    assert tk.candidates({"default": {"E1": 2.0, "E5": 2.0}, "8x1": {"E1": 1.9, "E5": 1.9}}) == ["8x1"]
    assert tk.candidates({"default": {"E1": 2.0, "E5": 2.0}, "8x1": {"E1": 1.9, "E5": 1.91}}) == []
