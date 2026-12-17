"""scripts/analyze_mqar_pilot.py: the ranking and stopping rule of EXPERIMENTS.md Amendment 13."""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_mqar_pilot as a


def make(root, cells, scale=None):
    """cells: {(model, pairs, lr): (seq_acc, token_acc)}; scale: {(model, pairs, lr): min loss scale}."""
    root = pathlib.Path(root)
    root.mkdir()
    for (m, p, lr), (seq, tok) in cells.items():
        d = root / f"e4_{m}_p{p}_lr{lr:g}_s3"
        d.mkdir()
        (d / "metrics.jsonl").write_text(json.dumps({"step": 100, "loss": 1.0, "grad_norm": 1.0, "loss_scale": (scale or {}).get((m, p, lr), 65536.0)}) + "\n")
        (d / "summary.json").write_text(json.dumps({"seq_acc": seq, "token_acc": tok, "steps": 6000}))
    return a.decide(a.load(root))


def full(t4, t8=(0.0, 0.0, 0.0), m4=(0.0, 0.0, 0.0), m8=(0.0, 0.0, 0.0)):
    cells = {}
    for model, p, vals in (("transformer", 4, t4), ("transformer", 8, t8), ("mamba", 4, m4), ("mamba", 8, m8)):
        for lr, v in zip((3e-4, 1e-3, 3e-3), vals):
            cells[(model, p, lr)] = (v, 0.3 + v / 2)
    return cells


def test_below_threshold_stops(tmp_path):
    r = make(tmp_path / "r", full((0.05, 0.89, 0.2)))
    assert r["decision"].startswith("report and stop") and r["redo_lr"] is None and r["transformer_best_seq_acc_at_4_pairs"] == 0.89


def test_threshold_is_inclusive_and_redo_lrs_follow_the_rule(tmp_path):
    r = make(tmp_path / "r", full((0.05, 0.9, 0.2), m4=(0.3, 0.6, 0.6), m8=(0.0, 0.1, 0.4)))
    assert r["decision"].startswith("draft") and r["redo_lr"] == {"transformer": 1e-3, "mamba": 3e-3}     # Mamba: tie at 4 pairs, broken by 8 pairs


def test_full_tie_goes_to_the_lower_lr(tmp_path):
    r = make(tmp_path / "r", full((1.0, 1.0, 1.0), t8=(0.2, 0.2, 0.2)))
    assert r["redo_lr"]["transformer"] == 3e-4


def test_a_failed_run_is_last_and_never_counts(tmp_path):
    cells = full((0.05, 0.95, 0.2))
    r = make(tmp_path / "r", cells, scale={("transformer", 4, 1e-3): 0.5})
    assert r["decision"].startswith("report and stop") and r["failed_runs"] == ["e4_transformer_p4_lr0.001_s3"]
    assert r["ranking"]["transformer"][-1] == "e4_transformer_p4_lr0.001_s3"


def test_ranking_by_sequence_then_token_accuracy(tmp_path):
    cells = {("transformer", 4, 3e-4): (0.5, 0.7), ("transformer", 4, 1e-3): (0.5, 0.8), ("transformer", 8, 1e-3): (0.6, 0.6)}
    r = make(tmp_path / "r", cells)
    assert r["ranking"]["transformer"] == ["e4_transformer_p8_lr0.001_s3", "e4_transformer_p4_lr0.001_s3", "e4_transformer_p4_lr0.0003_s3"]


def test_only_4_pairs_count_for_the_threshold(tmp_path):
    r = make(tmp_path / "r", full((0.5, 0.6, 0.2), t8=(0.95, 0.95, 0.95)))
    assert r["decision"].startswith("report and stop")


def test_redo_lr_is_chosen_among_healthy_4_pair_runs(tmp_path):
    r = make(tmp_path / "r", full((0.95, 0.5, 0.99), t8=(0.1, 0.9, 0.0)), scale={("transformer", 4, 3e-3): 0.5})
    assert r["decision"].startswith("draft") and r["redo_lr"]["transformer"] == 3e-4         # 3e-3 scored higher but failed numerically
