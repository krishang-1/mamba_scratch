"""scripts/analyze_mqar_ablation.py: the reading rule of Amendment 20."""
import itertools
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_mqar_ablation as a
import mqar_ablation as m

CELLS = list(itertools.product([False, True], repeat=3))


def write(root, acc, seeds=(0, 1)):
    """acc: function (all_queried, echo_value, power_law, seed) -> token accuracy."""
    root = pathlib.Path(root)
    root.mkdir()
    for s in seeds:
        for c in CELLS:
            t = acc(*c, s)
            rec = {"cell": m.cell_name(c), "all_queried": c[0], "echo_value": c[1], "power_law": c[2], "seed": s, "token_acc": t, "seq_acc": t / 2}
            (root / f"{m.cell_name(c)}_s{s}.json").write_text(json.dumps(rec))
    return a.analyse(a.load(root))


def test_one_factor_that_is_both_sufficient_and_necessary(tmp_path):
    r = write(tmp_path / "r", lambda q, e, p, s: 1.0 if e else 0.35)
    f = r["factors"]
    assert f["echo_value"]["sufficient"] and f["echo_value"]["necessary"] and abs(f["echo_value"]["main_effect_token_acc"] - 0.65) < 1e-12
    assert not f["all_queried"]["sufficient"] and not f["all_queried"]["necessary"] and f["all_queried"]["main_effect_token_acc"] == 0.0
    assert r["seeds_with_gap"] == [0, 1]


def test_needs_two_factors_together(tmp_path):
    """Learned only when echo and power-law are both on: neither alone is sufficient, each is necessary."""
    r = write(tmp_path / "r", lambda q, e, p, s: 1.0 if (e and p) else 0.3)
    f = r["factors"]
    assert not f["echo_value"]["sufficient"] and f["echo_value"]["necessary"]
    assert not f["power_law"]["sufficient"] and f["power_law"]["necessary"]
    assert not f["all_queried"]["necessary"]


def test_threshold_is_inclusive_and_every_seed_is_needed(tmp_path):
    r = write(tmp_path / "a", lambda q, e, p, s: 0.9 if q else 0.2)
    assert r["factors"]["all_queried"]["sufficient"]
    r = write(tmp_path / "b", lambda q, e, p, s: (1.0 if q else 0.2) if s == 0 else (1.0 if (q and e and p) else 0.2))
    assert not r["factors"]["all_queried"]["sufficient"]                   # sufficient in seed 0 only


def test_a_seed_without_the_gap_is_left_out(tmp_path):
    """Seed 1's corners do not reproduce the gap (ours learned too): only seed 0 is read."""
    r = write(tmp_path / "r", lambda q, e, p, s: 1.0 if (e or s == 1) else 0.3)
    assert r["seeds_with_gap"] == [0] and r["seeds_without_gap"] == [1]
    assert r["factors"]["echo_value"]["sufficient"] and r["factors"]["echo_value"]["necessary"]


def test_no_gap_means_no_reading(tmp_path):
    r = write(tmp_path / "r", lambda q, e, p, s: 1.0)
    assert r["seeds_with_gap"] == [] and not any(v["sufficient"] or v["necessary"] for v in r["factors"].values())


def test_incomplete_seed_is_not_read(tmp_path):
    root = tmp_path / "r"
    write(root, lambda q, e, p, s: 1.0 if e else 0.3)
    (root / f"{m.cell_name((True, True, True))}_s1.json").unlink()
    r = a.analyse(a.load(root))
    assert r["complete_seeds"] == [0] and r["seeds_with_gap"] == [0]


def test_runner_builds_the_task_each_cell_names(tmp_path, monkeypatch):
    """scripts/mqar_ablation.py's one(): the cell's switches reach MQARVariantTask in the right order (train() replaced to capture a batch)."""
    import torch
    import mamba.train
    from mamba.data import MQARVariantTask, mqar_variant_batch
    seen = {}

    def fake_train(model, make_batch, cfg, run, **kw):
        seen["batch"], seen["cfg"] = make_batch("train", 0), cfg
        return {"token_acc": 0.0, "seq_acc": 0.0, "loss": 1.0}
    monkeypatch.setattr(mamba.train, "train", fake_train)
    for c in [(True, False, False), (False, True, False), (False, False, True)]:
        rec = m.one(c, 1, 3000, tmp_path, 1)
        want = mqar_variant_batch(MQARVariantTask(seq_len=256, n_pairs=4, n_keys=16, n_values=16, all_queried=c[0], echo_value=c[1], power_law=c[2]), 64, 1, "train", 0)
        assert all(torch.equal(x, y) for x, y in zip(seen["batch"], want)) and rec["cell"] == m.cell_name(c)
        assert (rec["all_queried"], rec["echo_value"], rec["power_law"]) == c
    assert m.cell_name((True, False, True)) == "qall_echo0_pow" and len(set(map(m.cell_name, m.CELLS))) == 8
    cfg = seen["cfg"]
    assert (cfg.steps, cfg.batch_size, cfg.lr, cfg.weight_decay, cfg.warmup_steps, cfg.eval_batches, cfg.amp) == (3000, 64, 1e-3, 0.1, 100, 16, False)


def test_main_reads_several_folders_and_refuses_a_run_present_twice(tmp_path):
    write(tmp_path / "a", lambda q, e, p, s: 1.0 if p else 0.35, seeds=(0, 1))
    write(tmp_path / "b", lambda q, e, p, s: 1.0 if p else 0.35, seeds=(2, 3))
    a.main([str(tmp_path / "a"), str(tmp_path / "b")], str(tmp_path / "out"))
    res = json.loads((tmp_path / "out.json").read_text())
    assert sorted({r["seed"] for r in res["runs"]}) == [0, 1, 2, 3] and res["factors"]["power_law"]["sufficient"]
    write(tmp_path / "c", lambda q, e, p, s: 1.0, seeds=(3,))
    try:
        a.main([str(tmp_path / "b"), str(tmp_path / "c")], str(tmp_path / "out2"))
        raise AssertionError("a run present twice was accepted")
    except SystemExit as e:
        assert "more than one folder" in str(e)
