import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_e4 as a4


def make(tmp_path, acc, scale=None):
    """acc: {(model, pairs, seed): token_acc}; scale: {(model, pairs, seed): min loss scale} for a failed run."""
    for (m, p, s), v in acc.items():
        d = tmp_path / f"e4_{m}_p{p}_lr0.001_s{s}"
        d.mkdir()
        sc = (scale or {}).get((m, p, s), 65536.0)
        (d / "metrics.jsonl").write_text(json.dumps({"step": 100, "loss": 0.5, "grad_norm": 1.0, "loss_scale": sc}) + "\n")
        (d / "summary.json").write_text(json.dumps({"token_acc": v, "seq_acc": v / 2}))
    return tmp_path


def grid(mamba, transformer, seeds=(0, 1, 2)):
    return {(m, p, s): f(p, s) for m, f in (("mamba", mamba), ("transformer", transformer)) for p in (4, 32) for s in seeds}


def test_supported_when_mamba_loses_more_with_pairs_in_every_seed(tmp_path):
    acc = grid(lambda p, s: 1.0 if p == 4 else 0.2 + 0.01 * s, lambda p, s: 1.0 if p == 4 else 0.9 + 0.01 * s)
    r = a4.c6(a4.load(make(tmp_path, acc)))
    assert r["reading"] == "supported" and r["d4_minus_d32_mean"] > 0.6


def test_against_when_the_transformer_loses_more(tmp_path):
    acc = grid(lambda p, s: 1.0 if p == 4 else 0.9 + 0.01 * s, lambda p, s: 1.0 if p == 4 else 0.2 + 0.01 * s)
    assert a4.c6(a4.load(make(tmp_path, acc)))["reading"] == "against"


def test_not_resolved_when_the_interval_includes_zero(tmp_path):
    acc = grid(lambda p, s: [0.5, 0.9, 0.2][s], lambda p, s: [0.6, 0.3, 0.8][s] if p == 4 else [0.2, 0.9, 0.4][s])
    assert a4.c6(a4.load(make(tmp_path, acc)))["literal"] == "not resolved"


def test_a_failed_run_makes_it_not_assessable_and_keeps_the_literal_output(tmp_path):
    acc = grid(lambda p, s: 1.0 if p == 4 else 0.2 + 0.01 * s, lambda p, s: 1.0 if p == 4 else 0.9 + 0.01 * s)
    r = a4.c6(a4.load(make(tmp_path, acc, scale={("mamba", 32, 1): 1e-9})))
    assert r["literal"] == "supported" and r["reading"].startswith("not assessable: numerical failure in 1 of 12 runs") and r["reading"].endswith("literal output: supported")


def test_a_failure_at_an_intermediate_pair_count_does_not_gate_c6(tmp_path):
    acc = grid(lambda p, s: 1.0 if p == 4 else 0.2 + 0.01 * s, lambda p, s: 1.0 if p == 4 else 0.9 + 0.01 * s)
    acc.update({("mamba", 8, s): 0.5 for s in range(3)})
    r = a4.c6(a4.load(make(tmp_path, acc, scale={("mamba", 8, 0): 1e-9})))
    assert r["reading"] == "supported"


def test_fewer_than_three_seeds_is_not_assessable(tmp_path):
    acc = grid(lambda p, s: 1.0 if p == 4 else 0.2 + 0.01 * s, lambda p, s: 1.0 if p == 4 else 0.9 + 0.01 * s, seeds=(0, 1))
    r = a4.c6(a4.load(make(tmp_path, acc)))
    assert r["reading"].startswith("not assessable") and "literal output" in r["reading"]


def test_a_positive_mean_with_an_interval_that_includes_zero_is_not_resolved(tmp_path):
    acc = grid(lambda p, s: [0.9, 0.5, 0.5][s] if p == 4 else 0.1, lambda p, s: 0.5 if p == 4 else 0.1)         # slopes 0.4, 0.0, 0.0: mean 0.13, half-width 0.57
    r = a4.c6(a4.load(make(tmp_path, acc)))
    assert r["d4_minus_d32_mean"] > 0 and r["literal"] == "not resolved"


def test_one_seed_is_not_assessable_not_an_error(tmp_path):
    acc = grid(lambda p, s: 1.0, lambda p, s: 0.5, seeds=(0,))
    assert a4.c6(a4.load(make(tmp_path, acc)))["reading"].startswith("not assessable")
