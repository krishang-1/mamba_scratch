"""scripts/analyze_c9.py: C9 of EXPERIMENTS.md Amendment 14 applied as written (primary at L=4096 only, health gate, fresh seeds only)."""
import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_c9 as c


def make(root, accs, scale=None, no_lengths=()):
    """accs: {(arm, seed): {L: seq acc}}; scale: {(arm, seed): min loss scale}; no_lengths: runs without lengths.json."""
    root = pathlib.Path(root)
    root.mkdir(exist_ok=True)
    for (arm, s), by_len in accs.items():
        d = root / f"e3ih_mamba_{arm}_lr0.001_s{s}"
        d.mkdir()
        (d / "metrics.jsonl").write_text(json.dumps({"step": 100, "loss": 0.5, "grad_norm": 1.0, "loss_scale": (scale or {}).get((arm, s), 65536.0)}) + "\n")
        (d / "summary.json").write_text(json.dumps({"seq_acc": 1.0}))
        if (arm, s) not in no_lengths:
            (d / "lengths.json").write_text(json.dumps({L: {"seq_acc": v, "n_seq": 1024} for L, v in by_len.items()}))
    return c.c9(c.load(root))


def grid(default, nodelta, other=None):
    """default, nodelta: seq acc at 4096 for seeds 3..7; other: the same at 1024 (default 1.0 for both arms elsewhere)."""
    out = {}
    for i, s in enumerate(c.SEEDS):
        for arm, v in (("default", default[i]), ("nodelta", nodelta[i])):
            out[(arm, s)] = {"256": 1.0, "1024": (other or {}).get((arm, s), 1.0), "4096": v, "16384": 0.5}
    return out


def test_for_against_and_not_resolved_at_4096(tmp_path):
    r = make(tmp_path / "a", grid([0.9, 1.0, 0.95, 0.85, 1.0], [0.3, 0.2, 0.4, 0.25, 0.1]))
    assert r["C9"]["reading"] == "for" and r["C9"]["n"] == 5 and r["C9"]["lo"] > 0 and r["C9"]["length"] == 4096
    r = make(tmp_path / "b", grid([0.3, 0.2, 0.4, 0.25, 0.1], [0.9, 1.0, 0.95, 0.85, 1.0]))
    assert r["C9"]["reading"] == "against" and r["C9"]["hi"] < 0
    r = make(tmp_path / "c", grid([0.9, 0.2, 0.95, 0.3, 1.0], [0.3, 0.9, 0.4, 0.8, 0.9]))
    assert r["C9"]["reading"] == "not resolved" and r["C9"]["lo"] <= 0 <= r["C9"]["hi"]


def test_both_at_the_ceiling_is_not_resolved(tmp_path):
    r = make(tmp_path, grid([1.0] * 5, [1.0] * 5))
    assert r["C9"]["mean"] == 0 and r["C9"]["half_width_95"] == 0 and r["C9"]["reading"] == "not resolved"


def test_secondary_lengths_do_not_count(tmp_path):
    other = {("nodelta", s): 0.1 for s in c.SEEDS}                     # a large effect at 1024 only
    r = make(tmp_path, grid([0.9, 0.2, 0.95, 0.3, 1.0], [0.3, 0.9, 0.4, 0.8, 0.9], other))
    assert r["by_length"]["1024"]["reading"] == "for" and r["C9"]["reading"] == "not resolved"


def test_interval_uses_df_n_minus_1_on_the_paired_differences(tmp_path):
    r = make(tmp_path, grid([0.9, 1.0, 0.95, 0.85, 1.0], [0.3, 0.2, 0.4, 0.25, 0.1]))
    d = [0.6, 0.8, 0.55, 0.6, 0.9]
    m = sum(d) / 5
    sd = (sum((x - m) ** 2 for x in d) / 4) ** 0.5
    assert abs(r["C9"]["mean"] - m) < 1e-12 and abs(r["C9"]["half_width_95"] - 2.776 * sd / 5 ** 0.5) < 1e-12


def test_a_failed_run_drops_its_seed_and_three_pairs_are_needed(tmp_path):
    r = make(tmp_path / "a", grid([0.9, 1.0, 0.95, 0.85, 1.0], [0.3, 0.2, 0.4, 0.25, 0.1]), scale={("nodelta", 4): 0.5})
    assert r["seeds_used"] == [3, 5, 6, 7] and r["seeds_dropped"] == [4] and r["failed_runs"] == ["nodelta_s4"] and r["C9"]["n"] == 4
    r = make(tmp_path / "b", grid([0.9, 1.0, 0.95, 0.85, 1.0], [0.3, 0.2, 0.4, 0.25, 0.1]), scale={("nodelta", 4): 0.5, ("default", 5): 0.25}, no_lengths={("default", 6)})
    assert r["seeds_used"] == [3, 7] and r["C9"]["reading"].startswith("not assessable")
    assert r["failed_runs"] == ["default_s5", "default_s6", "nodelta_s4"]           # a run without lengths.json is a failed run, named, not silently absent


def test_seeds_0_to_2_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="fresh seeds"):
        make(tmp_path, {("default", 0): {"4096": 1.0}, ("nodelta", 0): {"4096": 0.2}})


def test_files_are_written(tmp_path):
    make(tmp_path / "runs", grid([0.9, 1.0, 0.95, 0.85, 1.0], [0.3, 0.2, 0.4, 0.25, 0.1]))
    c.main(str(tmp_path / "runs"), str(tmp_path / "c9"))
    res = json.loads((tmp_path / "c9.json").read_text())
    md = (tmp_path / "c9.md").read_text()
    assert res["C9"]["reading"] == "for" and "| 4096 (C9) |" in md and "| 1024 (secondary) |" in md
