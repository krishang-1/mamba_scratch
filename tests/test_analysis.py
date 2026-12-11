import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_results as ar

LENGTHS = (256, 512, 1024, 2048, 4096, 8192, 16384)


def make_e1(root, model, lr, seed, accs, loss256=0.1):
    """accs: dict length -> accuracy."""
    d = pathlib.Path(root) / f"e1_{model}_lr{lr:g}_s{seed}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"seq_acc": accs[256], "token_acc": accs[256], "eval_sequences": 1024}))
    (d / "lengths.json").write_text(json.dumps({str(L): {"seq_acc": a, "loss": loss256 if L == 256 else 1.0} for L, a in accs.items()}))


def flat(v, at256=None):
    return {L: (v if at256 is None or L != 256 else at256) for L in LENGTHS}


def build(tmp_path, mamba, transformer, lrs=(2e-4, 1e-3)):
    """mamba / transformer: {lr: [per-seed accuracy at every length]} """
    for model, cells in (("mamba", mamba), ("transformer", transformer)):
        for lr, vals in cells.items():
            for seed, v in enumerate(vals):
                make_e1(tmp_path, model, lr, seed, flat(v) if not isinstance(v, dict) else v)
    return ar.load_runs(tmp_path)


def test_better_lr_by_mean_accuracy_at_256(tmp_path):
    runs = build(tmp_path, {2e-4: [0.5, 0.6, 0.7], 1e-3: [1.0, 1.0, 1.0]}, {2e-4: [1.0] * 3, 1e-3: [0.1] * 3})
    assert ar.better_lr(runs, "mamba") == 1e-3 and ar.better_lr(runs, "transformer") == 2e-4


def test_better_lr_tie_goes_to_lower_loss(tmp_path):
    for lr, loss in ((2e-4, 0.30), (1e-3, 0.05)):
        for s in range(3):
            make_e1(tmp_path, "mamba", lr, s, flat(0.999 if lr == 2e-4 else 1.0), loss256=loss)
    assert ar.better_lr(ar.load_runs(tmp_path), "mamba") == 1e-3            # 0.001 apart (< 0.01): lower loss wins
    make_e1(tmp_path, "mamba", 3e-3, 0, flat(0.9), loss256=0.0)
    assert ar.better_lr(ar.load_runs(tmp_path), "mamba") == 1e-3            # 0.1 apart: not a tie, loss ignored


def test_c1_supported_against_not_resolved_and_not_assessable(tmp_path_factory):
    good, bad = [1.0, 1.0, 1.0], [0.07, 0.1, 0.06]
    run = lambda m, t: ar.c1_verdict(build(tmp_path_factory.mktemp("r"), {2e-4: m}, {2e-4: t}))
    # Mamba perfect at 4096, transformer at chance after learning 256: paired difference large and positive
    t_extrap = [{**flat(0.1), 256: 1.0}, {**flat(0.12), 256: 1.0}, {**flat(0.08), 256: 1.0}]
    r = run(good, t_extrap)
    assert r["verdict"] == "supported" and r["paired_mean"] > 0.8
    # a Mamba seed below 0.9 at 4096
    assert run([1.0, 1.0, {**flat(0.5), 256: 1.0}], t_extrap)["verdict"] == "against"
    # transformer clearly better than Mamba (both above 0.9 only for the transformer)
    assert run([{**flat(0.5), 256: 1.0}] * 3, [1.0, 1.0, 1.0])["verdict"] == "against"
    # both perfect everywhere: difference 0 +- 0: not resolved, not 'equal'
    assert run(good, good)["verdict"] == "not resolved"
    # noisy small positive difference with the interval including 0
    assert run([1.0, 0.95, 0.9], [0.98, 0.99, 0.5])["verdict"] == "not resolved"
    # both failed at 256
    assert run(bad, bad)["verdict"].startswith("not assessable: both models failed")
    # only the transformer failed at 256: assessable, and flagged
    r = run(good, bad)
    assert r["verdict"] == "supported" and r["transformer_solves_L256_in_every_seed"] is False
    # Mamba seeds just below the 0.9 line (0.85) fail the criterion even though they are far above chance
    assert run([1.0, 1.0, {**flat(0.85), 256: 1.0}], t_extrap)["verdict"] == "against"
    # Mamba above 0.9 everywhere, mean difference negative but the interval includes 0: not 'against'
    assert run([0.9, 0.95, 0.91], [1.0, 0.92, 0.99])["verdict"] == "not resolved"


def test_better_lr_reads_the_training_length_not_another_length(tmp_path):
    for s in range(3):
        make_e1(tmp_path, "mamba", 2e-4, s, {**flat(0.1), 256: 1.0})
        make_e1(tmp_path, "mamba", 1e-3, s, {**flat(1.0), 256: 0.5})
    assert ar.better_lr(ar.load_runs(tmp_path), "mamba") == 2e-4


def test_c1_uses_each_models_own_better_lr(tmp_path):
    runs = build(tmp_path, {2e-4: [0.3] * 3, 1e-3: [1.0] * 3}, {2e-4: [{**flat(0.1), 256: 1.0}] * 3, 1e-3: [0.1] * 3})
    r = ar.c1_verdict(runs)
    assert (r["mamba_lr"], r["transformer_lr"]) == (1e-3, 2e-4) and r["verdict"] == "supported"


def make_e2a(root, model, seed, seq_acc):
    d = pathlib.Path(root) / f"e2a_{model}_lr0.001_s{seed}"
    d.mkdir(parents=True)
    (d / "summary.json").write_text(json.dumps({"seq_acc": seq_acc, "token_acc": min(1.0, seq_acc + 0.1), "eval_sequences": 1024}))


def test_c2_outcomes_and_e2a_tables(tmp_path):
    for s, v in enumerate([0.95, 0.99, 0.92]):
        make_e2a(tmp_path, "mamba", s, v)
    for s, v in enumerate([1.0, 1.0, 1.0]):
        make_e2a(tmp_path, "transformer", s, v)
    e2a = ar.e2a_tables(ar.load_runs(tmp_path))
    assert e2a["mamba"]["n_seeds"] == 3 and e2a["mamba"]["seq_acc_mean"] == pytest.approx((0.95 + 0.99 + 0.92) / 3)
    assert e2a["exploratory_paired_mamba_minus_transformer"]["mean"] == pytest.approx(-(0.05 + 0.01 + 0.08) / 3)
    assert "necessary condition of C2 met" in ar.c2_outcome(e2a) and "not assessed" in ar.c2_outcome(e2a)
    e2a["mamba"]["seq_acc_by_seed"][2] = 0.89
    assert ar.c2_outcome(e2a).startswith("not resolved at this budget")
    e2a["mamba"]["seq_acc_by_seed"].pop(2)
    assert ar.c2_outcome(e2a).startswith("incomplete")


def test_plots_are_written(tmp_path):
    pytest.importorskip("matplotlib")
    import plot_results as pr
    runs = tmp_path / "runs"
    runs.mkdir()
    build(runs, {2e-4: [1.0, 1.0, 1.0]}, {2e-4: [{**flat(0.1), 256: 1.0}] * 3})
    pr.plot_length(runs, tmp_path / "len.png")
    d = runs / "e1_mamba_lr0.0002_s0"
    (d / "metrics.jsonl").write_text("\n".join(json.dumps({"step": s, "eval_seq_acc": a}) for s, a in ((100, 0.1), (200, 0.5))))
    pr.plot_curves(runs, tmp_path / "curves.png", metric="seq_acc", chance=0.07)
    assert (tmp_path / "len.png").stat().st_size > 5000 and (tmp_path / "curves.png").stat().st_size > 5000
