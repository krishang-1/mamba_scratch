"""scripts/analyze_e1_long.py: the question of Amendment 15 (all seeds >= 0.9 at L=4096 after 150,000 steps) and the exploratory paired differences."""
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_e1_long as a


def make(root, accs, steps, scale=None, no_lengths=()):
    """accs: {seed: seq acc at 4096} (1.0 at 256); scale: {seed: min loss scale}."""
    root = pathlib.Path(root)
    root.mkdir()
    for s, v in accs.items():
        d = root / f"e1_mamba_lr0.001_s{s}"
        d.mkdir()
        (d / "metrics.jsonl").write_text(json.dumps({"step": 100, "loss": 0.5, "grad_norm": 1.0, "loss_scale": (scale or {}).get(s, 65536.0)}) + "\n")
        (d / "summary.json").write_text(json.dumps({"steps": steps}))
        if s not in no_lengths:
            (d / "lengths.json").write_text(json.dumps({"256": {"seq_acc": 1.0}, "4096": {"seq_acc": v}}))
    return a.load(root, steps)


def test_yes_only_if_every_seed_reaches_0_9(tmp_path):
    short = make(tmp_path / "j", {0: 0.473, 1: 0.935, 2: 0.793}, 50_000)
    r = a.analyse(make(tmp_path / "l", {0: 0.95, 1: 0.9, 2: 0.99}, 150_000), short)
    assert r["all_seeds_at_least_0.9_at_4096"] == "yes"
    r = a.analyse(make(tmp_path / "l2", {0: 0.95, 1: 0.899, 2: 0.99}, 150_000), short)
    assert r["all_seeds_at_least_0.9_at_4096"] == "no"


def test_a_failed_run_makes_the_answer_no(tmp_path):
    short = make(tmp_path / "j", {0: 0.473, 1: 0.935, 2: 0.793}, 50_000)
    r = a.analyse(make(tmp_path / "l", {0: 0.95, 1: 0.99, 2: 0.99}, 150_000, scale={1: 0.5}), short)
    assert r["all_seeds_at_least_0.9_at_4096"] == "no" and r["failed_seeds"] == [1] and r["seeds_healthy"] == [0, 2]
    r = a.analyse(make(tmp_path / "l2", {0: 0.95, 1: 0.99, 2: 0.99}, 150_000, no_lengths={2}), short)
    assert r["all_seeds_at_least_0.9_at_4096"] == "no" and r["failed_seeds"] == [2]


def test_paired_difference_long_minus_short(tmp_path):
    short = make(tmp_path / "j", {0: 0.4, 1: 0.7, 2: 0.6}, 50_000)
    r = a.analyse(make(tmp_path / "l", {0: 0.6, 1: 0.9, 2: 0.81}, 150_000), short)
    d = r["long_minus_short"]["4096"]                    # differences 0.2, 0.2, 0.21: half-width 4.303 x 0.00577 / sqrt(3) = 0.014, resolved
    assert abs(d["mean"] - (0.2 + 0.2 + 0.21) / 3) < 1e-12 and d["n"] == 3 and d["reading"] == "first is larger"
    r = a.analyse(make(tmp_path / "l2", {0: 0.6, 1: 0.8, 2: 0.7}, 150_000), make(tmp_path / "j2", {0: 0.4, 1: 0.7, 2: 0.6}, 50_000))
    assert r["long_minus_short"]["4096"]["reading"].startswith("not resolved")          # 0.2, 0.1, 0.1: half-width 0.143 > mean 0.133
    assert r["long_minus_short"]["256"]["mean"] == 0


def test_wrong_step_count_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="expected 150000"):
        make(tmp_path / "l", {0: 0.9}, 50_000) and a.load(tmp_path / "l", 150_000)
