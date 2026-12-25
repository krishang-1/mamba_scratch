"""scripts/analyze_a22.py: C6's rule 17c per pair count on Amendment 22's runs, health from the job record, and its tables."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_a22 as a


def make(tmp_path, cells, failed=(), not_run=()):
    """cells: {(model, pairs, seed): seq_acc} (token acc = (1 + seq acc) / 2, so the two can be told apart); failed: run names the record marks failed. Returns the json result."""
    root = tmp_path / "runs"
    root.mkdir(parents=True)
    rec = {"runs": [], "not_run": list(not_run)}
    for (m, p, s), acc in cells.items():
        n = f"e4z_{m}_p{p}_lr0.003_s{s}"
        (root / n).mkdir()
        (root / n / "summary.json").write_text(json.dumps({"token_acc": (1 + acc) / 2, "seq_acc": acc}))
        evals = [{"step": k * 2500, "eval_seq_acc": acc * (k >= 3) * (0.6 if k == 3 else 1.0)} for k in (1, 2, 3, 4)]   # leaves the plateau at 7,500 (0.6 x acc), full at 10,000
        (root / n / "metrics.jsonl").write_text("\n".join(json.dumps(e) for e in [{"step": 100, "loss": 1.0, "grad_norm": 1.0, "loss_scale": 4096.0}] + evals) + "\n")
        rec["runs"].append({"run": n, "health": {"failed": n in failed, "min_loss_scale": 4096.0}})
    (root / "probe").mkdir()                                           # the probe's folder is not a run
    (tmp_path / "rec.json").write_text(json.dumps(rec))
    a.main(str(root), str(tmp_path / "rec.json"), str(tmp_path / "out"))
    return json.loads((tmp_path / "out.json").read_text()), (tmp_path / "out.md").read_text()


def grid(mamba, transformer, pairs=16):
    return {**{("mamba", pairs, s): v for s, v in zip((1, 2, 3), mamba)}, **{("transformer", pairs, s): v for s, v in zip((1, 2, 3), transformer)}}


def test_readings_of_rule_17c(tmp_path):
    assert make(tmp_path / "a", grid((0.99, 0.98, 0.97), (0.50, 0.60, 0.55)))[0]["by_pairs"]["16"]["c6_rule_as_c1"] == "for"
    assert make(tmp_path / "b", grid((0.99, 0.80, 0.97), (0.99, 0.99, 0.99)))[0]["by_pairs"]["16"]["c6_rule_as_c1"] == "against"
    assert make(tmp_path / "c", grid((1.0, 1.0, 1.0), (1.0, 1.0, 1.0)))[0]["by_pairs"]["16"]["c6_rule_as_c1"] == "not resolved"
    assert make(tmp_path / "d", grid((0.0, 0.1, 0.0), (0.0, 0.0, 0.15)))[0]["by_pairs"]["16"]["c6_rule_as_c1"] == "not assessable: both models failed (not a finding)"


def test_health_comes_from_the_record(tmp_path):
    res, md = make(tmp_path, grid((0.99, 0.98, 0.97), (0.5, 0.6, 0.55)), failed={"e4z_transformer_p16_lr0.003_s2"})
    assert res["by_pairs"]["16"]["c6_rule_as_c1"].startswith("not assessable: numerical failure in 1 of 6 runs")
    assert "| 2 | 0.980 (0.990) | 0.600 (0.800) | 4096 | 4096 | no |" in md


def test_missing_seed_and_a_pair_count_that_did_not_run(tmp_path):
    cells = {k: v for k, v in grid((0.99, 0.98, 0.97), (0.99, 0.99, 0.99)).items() if k[2] != 3}
    res, md = make(tmp_path, cells, not_run=[{"pairs": 16, "seed": 3, "reason": "budget rule"}, {"pairs": 64, "seed": None, "reason": "the 16-pair arm did not finish"}])
    assert res["by_pairs"]["16"]["c6_rule_as_c1"] == "not assessable: only 2 paired seeds ran"
    assert "## 64 pairs: not run (the 16-pair arm did not finish)" in md and "64" not in res["by_pairs"]


def test_both_pair_counts_and_the_paired_difference_line(tmp_path):
    res, md = make(tmp_path, {**grid((0.99, 0.98, 0.97), (0.50, 0.60, 0.55)), **grid((0.2, 0.3, 0.1), (0.9, 0.95, 0.92), pairs=64)})
    assert res["by_pairs"]["64"]["c6_rule_as_c1"] == "against"
    d = res["by_pairs"]["16"]["paired_seq_acc"]
    assert abs(d["mean"] - (0.99 + 0.98 + 0.97 - 0.5 - 0.6 - 0.55) / 3) < 1e-12
    assert f"Paired sequence accuracy difference, Mamba minus transformer: {d['mean']:+.3f} +- {d['half_width_95']:.3f} (95% t, n = 3)" in md


def test_first_eval_steps_at_0p5_and_0p9(tmp_path):
    res, md = make(tmp_path, grid((0.99, 0.0, 0.8), (0.0, 1.0, 0.0)))
    f = res["first_steps"]
    assert f["e4z_mamba_p16_lr0.003_s1"] == {"0.5": 7500, "0.9": 10000}                  # 0.594 at 7,500, 0.99 at 10,000
    assert f["e4z_mamba_p16_lr0.003_s3"] == {"0.5": 10000, "0.9": None}                  # 0.48 at 7,500, 0.8 at 10,000: never 0.9
    assert f["e4z_mamba_p16_lr0.003_s2"] == {"0.5": None, "0.9": None}
    assert "| e4z_mamba_p16_lr0.003_s1 | 7500 | 10000 |" in md and "| e4z_mamba_p16_lr0.003_s3 | 10000 | never |" in md
