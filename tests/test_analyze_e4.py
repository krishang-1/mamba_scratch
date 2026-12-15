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
