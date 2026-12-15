import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_len as al


def model(acc, finite=True, loss_ok=True):
    return {"seq_acc": {str(L): a for L, a in acc.items()}, "nonfinite_loss": not loss_ok, "params_finite": finite}


def result(**cells):
    """cells: variant -> {seed: {L: acc}}"""
    return {"models": {f"e3ih_mamba_{v}_lr0.001_s{s}": model(acc) for v, seeds in cells.items() for s, acc in seeds.items()}}


def test_paired_difference_to_default_per_length():
    r = result(default={s: {1024: 1.0, 4096: 0.9} for s in (0, 1, 2)}, nodelta={s: {1024: 0.5 - 0.01 * s, 4096: 0.4} for s in (0, 1, 2)})
    a = al.analyse(r)["by_length"]
    p = a[1024]["nodelta"]["paired_vs_default"]
    assert abs(p["mean"] - (-0.51)) < 1e-12 and p["reading"] == "first is smaller" and p["n"] == 3
    assert abs(a[4096]["nodelta"]["paired_vs_default"]["mean"] - (-0.5)) < 1e-12 and abs(a[4096]["nodelta"]["mean"] - 0.4) < 1e-12
    assert abs(a[1024]["nodelta"]["mean"] - 0.49) < 1e-12                      # the mean, not the largest value
    assert "paired_vs_default" not in a[1024]["default"]


def test_interval_including_zero_is_not_resolved():
    r = result(default={s: {256: 0.8} for s in (0, 1, 2)}, noB={0: {256: 1.0}, 1: {256: 0.5}, 2: {256: 0.8}})
    assert al.analyse(r)["by_length"][256]["noB"]["paired_vs_default"]["reading"].startswith("not resolved")


def test_non_finite_models_are_excluded_and_listed_and_skipped_ones_too():
    r = result(default={s: {256: 1.0} for s in (0, 1, 2)}, noC={s: {256: 0.0} for s in (0, 1, 2)})
    r["models"]["e3ih_mamba_noC_lr0.001_s1"] = model({256: 0.0}, finite=False)
    r["models"]["e3ih_mamba_noC_lr0.001_s2"] = model({256: 0.0}, loss_ok=False)
    r["models"]["e3ih_mamba_zoh_lr0.001_s0"] = {"skipped": "budget rule"}
    a = al.analyse(r)
    assert sorted(a["excluded_nonfinite"]) == ["e3ih_mamba_noC_lr0.001_s1", "e3ih_mamba_noC_lr0.001_s2"] and a["not_evaluated"] == ["e3ih_mamba_zoh_lr0.001_s0"]
    assert list(a["by_length"][256]["noC"]["seq_acc"]) == [0] and "paired_vs_default" not in a["by_length"][256]["noC"]      # one model left: no interval


def test_markdown_has_every_variant_and_length():
    r = result(default={s: {256: 1.0, 1024: 0.9} for s in (0, 1, 2)}, noB={s: {256: 1.0, 1024: 0.8} for s in (0, 1, 2)})
    md = al.markdown(al.analyse(r))
    assert "## L = 256" in md and "## L = 1024" in md and "| noB |" in md and "| default |" in md and "cannot settle C3" in md
