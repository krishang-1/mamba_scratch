import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_e3 as a3


def make(tmp_path, seq, scale=None):
    """seq: {(variant, seed): seq_acc}; token accuracy is 0.5 + seq / 2 (a different function, so the two columns cannot be swapped unnoticed); scale: {(variant, seed): min loss scale} for a failed run."""
    for (v, s), x in seq.items():
        d = tmp_path / f"e3ih_mamba_{v}_lr0.001_s{s}"
        d.mkdir()
        (d / "metrics.jsonl").write_text(json.dumps({"step": 100, "loss": 0.5, "grad_norm": 1.0, "loss_scale": (scale or {}).get((v, s), 65536.0)}) + "\n")
        (d / "summary.json").write_text(json.dumps({"token_acc": 0.5 + x / 2, "seq_acc": x}))
    return tmp_path


def grid(**by_variant):
    return {(v, s): f(s) for v, f in by_variant.items() for s in (0, 1, 2)}


def run(tmp_path, **kw):
    r = a3.load(make(tmp_path, grid(**kw)))
    return {v: a3.against_default(v, r, r["default"]) for v in r if v != "default"}


def test_paired_difference_to_default_and_criterion_label(tmp_path):
    out = run(tmp_path, default=lambda s: 0.9 + 0.01 * s, nodelta=lambda s: 0.5 + 0.01 * s, noconv=lambda s: 0.9 + 0.01 * s - 0.2)
    d = out["nodelta"]
    assert d["criterion"] == "C3" and out["noconv"]["criterion"] == "C4"
    assert abs(d["paired_seq_acc"]["mean"] + 0.4) < 1e-12 and d["paired_seq_acc"]["reading"] == "first is smaller"
    assert abs(d["paired_token_acc"]["mean"] + 0.2) < 1e-12 and d["status"] == "all runs healthy"


def test_interval_including_zero_is_not_resolved(tmp_path):
    out = run(tmp_path, default=lambda s: 0.8, noB=lambda s: [0.9, 0.5, 0.8][s])
    assert out["noB"]["paired_seq_acc"]["reading"].startswith("not resolved")


def c5(tmp_path, name, diffs):
    (tmp_path / name).mkdir()
    out = run(tmp_path / name, default=lambda s: 0.8, zoh=lambda s: 0.8 + diffs[s])["zoh"]
    return out["c5"], out["paired_seq_acc"]


def test_c5_needs_narrow_interval_as_well_as_including_zero(tmp_path):
    both, p = c5(tmp_path, "a", [-0.005, 0.0, 0.005])                  # half-width 0.012, full 0.025
    assert both["includes_0"] and both["no_difference_if_half_width_below_0.05"] and both["no_difference_if_full_width_below_0.05"]
    mid, p = c5(tmp_path, "b", [-0.01208, 0.0, 0.01208])             # half-width 0.030, full 0.060: the two readings of "narrower than 0.05" differ
    assert mid["includes_0"] and mid["no_difference_if_half_width_below_0.05"] and not mid["no_difference_if_full_width_below_0.05"]
    assert abs(p["full_width"] - 2 * p["half_width_95"]) < 1e-12
    over, _ = c5(tmp_path, "e", [-0.0282, 0.0, 0.0282])                # half-width 0.070: includes 0 but is not narrow by either reading
    assert over["includes_0"] and not over["no_difference_if_half_width_below_0.05"] and not over["no_difference_if_full_width_below_0.05"]
    wide, _ = c5(tmp_path, "c", [-0.3, 0.0, 0.3])                      # half-width 0.75
    assert wide["includes_0"] and not wide["no_difference_if_half_width_below_0.05"] and not wide["no_difference_if_full_width_below_0.05"]
    off, _ = c5(tmp_path, "d", [0.2, 0.201, 0.199])                    # narrow but 0.2 away from the default: a difference, not "no difference"
    assert not off["includes_0"] and not off["no_difference_if_half_width_below_0.05"] and not off["no_difference_if_full_width_below_0.05"]


def test_a_failed_run_is_flagged_and_numbers_kept(tmp_path):
    r = a3.load(make(tmp_path, grid(default=lambda s: 0.9, noC=lambda s: 0.5), scale={("noC", 1): 1e-9}))
    d = a3.against_default("noC", r, r["default"])
    assert d["status"].startswith("not assessable: numerical failure in 1 runs") and d["failed_seeds"] == [1]
    assert abs(d["paired_seq_acc"]["mean"] + 0.4) < 1e-12


def test_a_failed_default_seed_makes_every_variant_not_assessable(tmp_path):
    r = a3.load(make(tmp_path, grid(default=lambda s: 0.9, noC=lambda s: 0.5), scale={("default", 0): 1e-9}))
    assert a3.against_default("noC", r, r["default"])["status"].startswith("not assessable")


def test_fewer_than_three_paired_seeds(tmp_path):
    r = a3.load(make(tmp_path, {("default", 0): .9, ("default", 1): .9, ("noC", 0): .5, ("noC", 1): .5}))
    assert a3.against_default("noC", r, r["default"])["status"].startswith("not assessable: fewer than 3")
