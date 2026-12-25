"""scripts/probe_a23.py: the steps/s arithmetic and the rule that picks the packing k (most runs per hour, no run over 3x slower, memory under 90%)."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import probe_a23 as pr


def test_rate_uses_the_logged_wall_clock_between_two_steps(tmp_path):
    lines = [{"step": 100, "wall_s": 10.0, "loss": 3.0}, {"step": 200, "wall_s": 12.5, "loss": 2.9}, {"step": 200, "wall_s": 14.0, "eval_seq_acc": 0.0},
             {"step": 500, "wall_s": 20.0, "loss": 2.0}]
    (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
    assert pr.rate(tmp_path, 100, 500) == 400 / 10.0 and pr.rate(tmp_path, 100, 200) == 100 / 2.5      # eval lines are not loss lines


def cell(m, t, mem=0.5):
    """m, t: steps/s of each Mamba and transformer copy."""
    return {"steps_per_s": {"mamba": m, "transformer": t}, "runs_per_hour": sum(m + t) * 3600 / pr.FULL_STEPS,
            "peaks": {"gpus": {0: {"mem_frac_max": mem}, 1: {"mem_frac_max": 0.1}}}}


def test_pick_takes_most_runs_per_hour_within_both_limits():
    p = {"1": cell([40.0], [45.0]), "2": cell([30.0, 30.0], [35.0, 35.0]), "3": cell([20.0] * 3, [25.0] * 3), "4": cell([14.0] * 4, [16.0] * 4)}
    assert pr.pick(p) == "3"                                        # steps/s summed: 85, 130, 135, 120
    p["4"] = cell([20.0] * 4, [22.0] * 4)                           # 168 > 135: more runs per hour, slowdown 2.05x
    assert pr.pick(p) == "4" and p["4"]["fits"]
    p["4"] = cell([20.0, 20.0, 20.0, 13.0], [22.0] * 4)             # one copy 40 / 13 = 3.08x slower: excluded
    assert pr.pick(p) == "3" and not p["4"]["fits"] and p["4"]["max_slowdown"] > 3


def test_pick_excludes_memory_at_90_percent_and_slowdown_exactly_3_is_allowed():
    p = {"1": cell([30.0], [30.0]), "2": cell([15.0, 15.0], [20.0, 20.0], mem=0.9)}
    assert pr.pick(p) == "1"                                        # memory must stay under 90%
    p["2"] = cell([10.0, 10.0, 10.0], [11.0] * 3, mem=0.89)         # Mamba exactly 3x slower is allowed ("no more than 3x"); 63 > 60 steps/s
    assert pr.pick(p) == "2"


def test_peaks_per_gpu():
    s = [{"gpus": [{"gpu": 0.0, "util": 50.0, "mem_used": 4000.0, "mem_total": 16000.0}, {"gpu": 1.0, "util": 90.0, "mem_used": 1000.0, "mem_total": 16000.0}], "load1": 2.0},
         {"gpus": [{"gpu": 0.0, "util": 70.0, "mem_used": 8000.0, "mem_total": 16000.0}, {"gpu": 1.0, "util": 10.0, "mem_used": 2000.0, "mem_total": 16000.0}], "load1": 3.5},
         {"gpus": None, "load1": None}]
    p = pr.peaks(s)
    assert p["gpus"][0] == {"util_max": 70.0, "util_mean": 60.0, "mem_frac_max": 0.5} and p["gpus"][1]["mem_frac_max"] == 0.125 and p["load1_max"] == 3.5
