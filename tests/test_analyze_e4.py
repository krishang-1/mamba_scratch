import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_e4 as a4


def make(tmp_path, acc, scale=None):
    """acc: {(model, pairs, seed): token_acc}; scale: {(model, pairs, seed): min loss scale} for a failed run. Sequence accuracy is half the token accuracy."""
    for (m, p, s), v in acc.items():
        d = tmp_path / f"e4_{m}_p{p}_lr0.001_s{s}"
        d.mkdir()
        sc = (scale or {}).get((m, p, s), 65536.0)
        (d / "metrics.jsonl").write_text(json.dumps({"step": 100, "loss": 0.5, "grad_norm": 1.0, "loss_scale": sc}) + "\n")
        (d / "summary.json").write_text(json.dumps({"token_acc": v, "seq_acc": v / 2}))
    return tmp_path


def grid(mamba, transformer, pairs=(4, 32), seeds=(0, 1, 2)):
    return {(m, p, s): f(p, s) for m, f in (("mamba", mamba), ("transformer", transformer)) for p in pairs for s in seeds}


def test_paired_difference_and_wording_per_pair_count(tmp_path):
    acc = grid(lambda p, s: 0.9 + 0.01 * s, lambda p, s: 0.5 + 0.01 * s)
    r = a4.per_pairs(a4.load(make(tmp_path, acc)), 4)
    assert r["status"] == "all runs healthy"
    assert abs(r["paired_token_acc"]["mean"] - 0.4) < 1e-12 and r["paired_token_acc"]["reading"] == "first is larger"
    assert abs(r["paired_seq_acc"]["mean"] - 0.2) < 1e-12                                  # sequence accuracy is its own column, not a copy of the token one


def test_interval_including_zero_is_not_resolved(tmp_path):
    acc = grid(lambda p, s: [0.9, 0.5, 0.5][s], lambda p, s: 0.5)
    r = a4.per_pairs(a4.load(make(tmp_path, acc)), 4)
    assert r["paired_token_acc"]["mean"] > 0 and r["paired_token_acc"]["reading"].startswith("not resolved")


def test_a_failed_run_makes_only_its_pair_count_not_assessable_and_keeps_the_numbers(tmp_path):
    acc = grid(lambda p, s: 0.9, lambda p, s: 0.5)
    runs = a4.load(make(tmp_path, acc, scale={("mamba", 32, 1): 1e-9}))
    bad, good = a4.per_pairs(runs, 32), a4.per_pairs(runs, 4)
    assert bad["status"].startswith("not assessable: numerical failure in 1 of 6 runs") and bad["mamba"]["failed_seeds"] == [1]
    assert abs(bad["paired_token_acc"]["mean"] - 0.4) < 1e-12                               # the numbers it gave are still reported
    assert good["status"] == "all runs healthy"


def test_fewer_than_three_paired_seeds_is_not_assessable_and_one_seed_is_not_an_error(tmp_path):
    two = a4.per_pairs(a4.load(make(tmp_path / "x" if (tmp_path / "x").mkdir() is None else tmp_path, grid(lambda p, s: 0.9, lambda p, s: 0.5, seeds=(0, 1)))), 4)
    assert two["status"].startswith("not assessable: only 2 paired seeds")
    (tmp_path / "y").mkdir()
    one = a4.per_pairs(a4.load(make(tmp_path / "y", grid(lambda p, s: 0.9, lambda p, s: 0.5, seeds=(0,)))), 4)
    assert one["status"].startswith("not assessable: only 1") and "paired_token_acc" not in one


def test_no_composite_c6_verdict_is_produced(tmp_path):
    acc = grid(lambda p, s: 0.9, lambda p, s: 0.5)
    out = tmp_path / "res"
    out.mkdir()
    a4.main(str(make(tmp_path / "res", acc)), str(tmp_path / "prefix"))
    res = json.loads((tmp_path / "prefix.json").read_text())
    assert set(res) == {"by_pairs"} and "C6" not in json.dumps(res)


def test_a_failed_transformer_seed_gates_too(tmp_path):
    acc = grid(lambda p, s: 0.9, lambda p, s: 0.5)
    r = a4.per_pairs(a4.load(make(tmp_path, acc, scale={("transformer", 4, 2): 1e-9})), 4)
    assert r["status"].startswith("not assessable: numerical failure in 1 of 6 runs") and r["transformer"]["failed_seeds"] == [2]


def makez(tmp_path, seq, scale=None):
    """Zoology-format runs (Amendment 17): seq: {(model, pairs, seed): seq_acc}; token accuracy is set to 1 - seq so the rule cannot read the wrong column."""
    for (m, p, s), v in seq.items():
        d = tmp_path / f"e4z_{m}_p{p}_lr0.001_s{s}"
        d.mkdir()
        sc = (scale or {}).get((m, p, s), 65536.0)
        (d / "metrics.jsonl").write_text(json.dumps({"step": 100, "loss": 0.5, "grad_norm": 1.0, "loss_scale": sc}) + "\n")
        (d / "summary.json").write_text(json.dumps({"token_acc": 1 - v, "seq_acc": v}))
    return tmp_path


def rule(tmp_path, mamba, transformer, scale=None, p=4):
    return a4.c6_rule_as_c1(a4.load(makez(tmp_path, grid(mamba, transformer, pairs=(p,)), scale), "e4z"), p)


def test_c6_rule_for_needs_every_mamba_seed_at_0_9_and_the_interval_above_0(tmp_path):
    assert rule(tmp_path, lambda p, s: [0.90, 0.95, 1.0][s], lambda p, s: [0.2, 0.3, 0.25][s]) == "for"


def test_c6_rule_against_when_one_mamba_seed_is_below_0_9(tmp_path):
    assert rule(tmp_path, lambda p, s: [0.89, 1.0, 1.0][s], lambda p, s: 0.1 * s) == "against"


def test_c6_rule_against_when_the_transformer_is_better_resolved(tmp_path):
    assert rule(tmp_path, lambda p, s: [0.90, 0.91, 0.92][s], lambda p, s: [1.0, 1.0, 0.999][s]) == "against"


def test_c6_rule_not_resolved_when_mamba_passes_but_the_interval_includes_0(tmp_path):
    assert rule(tmp_path, lambda p, s: [1.0, 0.95, 0.95][s], lambda p, s: [0.5, 1.0, 0.9][s]) == "not resolved"


def test_c6_rule_both_failed_floor_is_inclusive_and_checked_before_against(tmp_path):
    assert rule(tmp_path, lambda p, s: 0.15, lambda p, s: [0.0, 0.1, 0.15][s]) == "not assessable: both models failed (not a finding)"
    (tmp_path / "b").mkdir()
    assert rule(tmp_path / "b", lambda p, s: 0.15, lambda p, s: [0.0, 0.1, 0.16][s]) == "against"          # one run above the floor: a finding


def test_c6_rule_health_comes_first_and_reads_e4z_runs_only(tmp_path):
    r = rule(tmp_path, lambda p, s: 1.0, lambda p, s: 0.1, scale={("transformer", 4, 2): 0.5})
    assert r.startswith("not assessable: numerical failure in 1 of 6 runs")
    make(tmp_path, {("mamba", 16, s): 1.0 for s in (0, 1, 2)})                                    # original-format runs beside them are not read as e4z
    assert (16,) not in [tuple({p for _, p in a4.load(tmp_path, "e4z")})] and all(p == 4 for _, p in a4.load(tmp_path, "e4z"))


def test_e4z_main_adds_the_reading_and_e4_main_does_not(tmp_path):
    makez(tmp_path, grid(lambda p, s: 1.0, lambda p, s: [0.2, 0.3, 0.4][s], pairs=(4, 16)))
    a4.main(str(tmp_path), str(tmp_path / "z"), "e4z")
    res = json.loads((tmp_path / "z.json").read_text())["by_pairs"]
    assert res["4"]["c6_rule_as_c1"] == "for" and res["16"]["c6_rule_as_c1"] == "for"
    make(tmp_path / "o" if (tmp_path / "o").mkdir() is None else tmp_path, grid(lambda p, s: 0.9, lambda p, s: 0.5))
    a4.main(str(tmp_path / "o"), str(tmp_path / "o4"))
    assert all("c6_rule_as_c1" not in r for r in json.loads((tmp_path / "o4.json").read_text())["by_pairs"].values())
