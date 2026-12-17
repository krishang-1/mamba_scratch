import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_e5 as a5


def make(tmp_path, mamba, trans, scale=None):
    """mamba, trans: {seed: val loss}; scale: {(model, seed): min loss scale} for a failed run."""
    for model, d in (("mamba", mamba), ("transformer", trans)):
        for s, v in d.items():
            r = tmp_path / f"e5_{model}_lr{0.01 if model == 'mamba' else 0.003:g}_s{s}"
            r.mkdir()
            (r / "metrics.jsonl").write_text(json.dumps({"step": 50, "loss": 2.0, "grad_norm": 1.0, "loss_scale": (scale or {}).get((model, s), 65536.0)}) + "\n")
            (r / "summary.json").write_text(json.dumps({"loss": v}))
    return a5.load(tmp_path)


def test_resolved_difference_that_is_not_parity(tmp_path):
    r = a5.c7(make(tmp_path, {0: 1.70, 1: 1.71, 2: 1.72}, {0: 1.78, 1: 1.78, 2: 1.78}))      # differences -0.08, -0.07, -0.06: mean -0.07, interval about [-0.095, -0.045]
    assert abs(r["paired"]["mean"] + 0.07) < 1e-12 and r["paired"]["reading"] == "first is smaller"
    assert r["parity"] is False and r["reading"].startswith("resolved difference, Mamba lower") and "not parity" in r["reading"]


def test_parity_needs_the_whole_interval_inside_0_05(tmp_path):
    r = a5.c7(make(tmp_path, {0: 1.80, 1: 1.81, 2: 1.80}, {0: 1.80, 1: 1.80, 2: 1.81}))
    assert r["parity"] is True and r["reading"].startswith("parity")
    r = a5.c7(make(tmp_path / "w" if (tmp_path / "w").mkdir() is None else tmp_path, {0: 1.80, 1: 1.86, 2: 1.80}, {0: 1.80, 1: 1.80, 2: 1.80}))     # mean +0.02, half-width about 0.1: includes 0, wider than 0.05
    assert r["parity"] is False and r["reading"].startswith("not resolved")


def test_tiny_spread_inside_0_05_is_parity(tmp_path):
    r = a5.c7(make(tmp_path, {0: 1.801, 1: 1.802, 2: 1.800}, {0: 1.800, 1: 1.800, 2: 1.799}))       # mean +0.0013, tiny spread: interval inside +-0.05, so parity
    assert r["parity"] is True


def test_one_failed_run_leaves_two_seeds_and_the_result_is_not_assessable(tmp_path):
    runs = make(tmp_path, {0: 1.7, 1: 1.7, 2: 1.7}, {0: 1.8, 1: 1.8, 2: 1.8}, scale={("transformer", 1): 0.5})
    r = a5.c7(runs)
    assert r["status"].startswith("not assessable: only 2 healthy paired seeds") and r["failed_runs"] == ["transformer_s1"] and r["reading"] is None
    assert r["val_loss"]["transformer"][1] == 1.8                                                  # the numbers it gave are still listed


def test_unpaired_seeds_are_not_used(tmp_path):
    r = a5.c7(make(tmp_path, {0: 1.7, 1: 1.7, 2: 1.7}, {0: 1.8, 1: 1.8}))
    assert r["seeds_used"] == [0, 1] and r["status"].startswith("not assessable")


def test_a_resolved_positive_difference_with_upper_end_beyond_0_05_is_not_parity(tmp_path):
    r = a5.c7(make(tmp_path, {0: 1.85, 1: 1.86, 2: 1.87}, {0: 1.80, 1: 1.80, 2: 1.80}))             # differences +0.05, +0.06, +0.07: lower end above -0.05, upper end above +0.05
    assert r["parity"] is False and r["reading"].startswith("resolved difference, Mamba higher") and r["paired"]["lo"] > -0.05 and r["paired"]["hi"] > 0.05


def test_two_run_folders_are_read_together_and_a_duplicate_seed_is_an_error(tmp_path):
    """Amendment 12: the refined C7 takes the transformer from the original E5 and Mamba from the rerun (or the reverse)."""
    (tmp_path / "orig").mkdir(), (tmp_path / "rerun").mkdir()
    make(tmp_path / "orig", {}, {0: 1.80, 1: 1.80, 2: 1.81})
    for s, v in {0: 1.70, 1: 1.71, 2: 1.72}.items():
        r = tmp_path / "rerun" / f"e5_mamba_lr0.02_s{s}"
        r.mkdir()
        (r / "metrics.jsonl").write_text(json.dumps({"step": 50, "loss": 2.0, "grad_norm": 1.0, "loss_scale": 65536.0}) + "\n")
        (r / "summary.json").write_text(json.dumps({"loss": v}))
    runs = a5.load([tmp_path / "orig", tmp_path / "rerun"])
    assert runs["mamba"][2]["lr"] == 0.02 and runs["mamba"][2]["val_loss"] == 1.72 and runs["transformer"][2]["val_loss"] == 1.81
    assert a5.c7(runs)["seeds_used"] == [0, 1, 2]
    make(tmp_path / "orig", {0: 1.9}, {})          # an original Mamba seed 0 next to the rerun's seed 0
    try:
        a5.load([tmp_path / "orig", tmp_path / "rerun"])
        raise AssertionError("duplicate seed not detected")
    except SystemExit as e:
        assert "mamba seed 0 found twice" in str(e)
