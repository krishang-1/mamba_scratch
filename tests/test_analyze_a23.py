"""scripts/analyze_a23.py: the exact tests against published values, the learned rule (early stop or scored >= 0.9), and that no verdict
is given unless all 2N runs finished healthy."""
import json
import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_a23 as a


def test_fisher_against_published_values():
    assert abs(a.fisher_two_sided(3, 1, 1, 3) - 0.4857) < 1e-4                  # Fisher's tea tasting: 0.4857
    assert abs(a.fisher_two_sided(1, 9, 11, 3) - 0.002759) < 1e-6               # R fisher.test(matrix(c(1, 11, 9, 3), 2)): 0.002759
    assert abs(a.fisher_two_sided(10, 0, 0, 10) - 2 / math.comb(20, 10)) < 1e-15
    assert a.fisher_two_sided(5, 5, 5, 5) == 1.0 and a.fisher_two_sided(0, 3, 0, 3) == 1.0


def test_clopper_pearson_against_closed_forms():
    lo, hi = a.clopper_pearson(0, 10)
    assert lo == 0.0 and abs(hi - (1 - 0.025 ** 0.1)) < 1e-9                   # x = 0: upper 1 - (alpha/2)^(1/n) = 0.3085
    lo, hi = a.clopper_pearson(10, 10)
    assert hi == 1.0 and abs(lo - 0.025 ** 0.1) < 1e-9
    lo, hi = a.clopper_pearson(5, 10)
    assert abs(lo - 0.187086) < 1e-5 and abs(hi - 0.812914) < 1e-5            # published 0.1871 to 0.8129
    assert abs(a.binom_cdf(4, 10, lo) - (1 - 0.025)) < 1e-9                       # definition: P(X >= 5 | lower) = 0.025


def test_power_is_alpha_or_less_under_the_null_and_grows_with_n():
    assert a.power(10, 0.5, 0.5) <= 0.05
    p10, p20 = a.power(10, 0.67, 0.33), a.power(20, 0.67, 0.33)
    assert 0 < p10 < p20 < 1
    exact = sum(math.comb(3, i) * 0.9 ** i * 0.1 ** (3 - i) * math.comb(3, j) * 0.1 ** j * 0.9 ** (3 - j)
                for i in range(4) for j in range(4) if a.fisher_two_sided(i, 3 - i, j, 3 - j) < 0.05)
    assert a.power(3, 0.9, 0.1) == exact == 0.0                                  # with 3 per model no table reaches p < 0.05 (best: 0.1)


def make(tmp_path, cells, n, status=None, failed=()):
    """cells: {(model, seed): (seq_acc, early_stopped_at, first step >= 0.9 or None)}."""
    root = tmp_path / "runs"
    root.mkdir(parents=True)
    rec = {"runs": {}, "sessions": []}
    for (m, s), (acc, early, first) in cells.items():
        run = f"e4z_{m}_p16_lr0.003_s{s}"
        (root / run).mkdir()
        (root / run / "summary.json").write_text(json.dumps({"seq_acc": acc, "token_acc": (1 + acc) / 2, "early_stopped_at": early, "steps_done": early or 90000}))
        ev = [{"step": 2500 * i, "eval_seq_acc": 0.0} for i in (1, 2)] + ([{"step": first, "eval_seq_acc": 0.95}] if first else [])
        (root / run / "metrics.jsonl").write_text("\n".join(map(json.dumps, ev)) + "\n")
        rec["runs"][run] = {"status": (status or {}).get(run, "done"), "health": {"failed": run in failed, "min_loss_scale": 1024.0, "reasons": ["x"] if run in failed else []}}
    (tmp_path / "rec.json").write_text(json.dumps(rec))
    a.main(str(root), str(tmp_path / "rec.json"), n, str(tmp_path / "out"))
    return json.loads((tmp_path / "out.json").read_text()), (tmp_path / "out.md").read_text()


def full(n, mamba_learned, transformer_learned):
    c = {}
    for i, s in enumerate(range(4, 4 + n)):
        c[("mamba", s)] = (1.0, 40000, 37500) if i < mamba_learned else (0.0, None, None)
        c[("transformer", s)] = (1.0, 15000, 12500) if i < transformer_learned else (0.0, None, None)
    return c


def test_learned_is_early_stop_or_scored_0p9():
    assert a.learned({"seq_acc": 0.5, "early_stopped_at": 30000}) and a.learned({"seq_acc": 0.9, "early_stopped_at": None})
    assert not a.learned({"seq_acc": 0.899, "early_stopped_at": None})


def test_full_set_gives_the_test_and_intervals(tmp_path):
    res, md = make(tmp_path, full(10, 10, 0), 10)
    assert res["learned_counts"] == {"mamba": 10, "transformer": 0} and abs(res["fisher_p"] - 2 / math.comb(20, 10)) < 1e-15
    assert res["verdict"].startswith("resolved") and res["clopper_pearson_95"]["transformer"][0] == 0.0
    assert res["median_first_check_0p9_learned"] == {"mamba": 37500, "transformer": None}
    res, md = make(tmp_path / "b", full(10, 6, 4), 10)
    assert res["verdict"].startswith("not resolved") and abs(res["fisher_p"] - a.fisher_two_sided(6, 4, 4, 6)) < 1e-15
    assert "| mamba | 10 of 10 | 6 | 0.600 (" in md and "| 4 | mamba | 1.000 (1.000) | yes | 40000 | 37500 | 40000 | yes |" in md
    res, md = make(tmp_path / "c", full(11, 8, 3), 11)                # 0.05 <= p < 0.10: not resolved at alpha 0.05
    assert 0.05 <= res["fisher_p"] < 0.1 and res["verdict"].startswith("not resolved")


def test_no_verdict_with_a_missing_cut_or_failed_run(tmp_path):
    c = full(4, 2, 2)
    del c[("transformer", 7)]
    res, md = make(tmp_path / "a", c, 4)
    assert res["verdict"].startswith("no verdict: 1 of 8") and "fisher_p" not in res and "| 7 | transformer | not started |" in md
    res, _ = make(tmp_path / "b", full(4, 2, 2), 4, status={"e4z_mamba_p16_lr0.003_s5": "cut"})
    assert res["verdict"].startswith("no verdict") and res["finished"]["mamba"] == 3
    res, _ = make(tmp_path / "c", full(4, 2, 2), 4, failed={"e4z_mamba_p16_lr0.003_s4"})
    assert res["verdict"].startswith("no verdict") and "numerically failed" in res["problems"][0]
