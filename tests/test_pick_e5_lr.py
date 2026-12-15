import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import pick_e5_lr as pk


def cells(losses, failed=()):
    return {lr: {"val_loss": v, "failed": lr in failed} for lr, v in losses.items()}


GRID = (3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def test_interior_minimum_is_bracketed_and_picked():
    r = pk.pick(cells(dict(zip(GRID, (3.2, 2.6, 2.3, 2.1, 2.6)))))
    assert r["lr"] == 1e-2 and r["status"] == "bracketed"


def test_edges_are_not_bracketed():
    assert pk.pick(cells(dict(zip(GRID, (3.2, 2.6, 2.3, 2.1, 1.9)))))["status"].startswith("optimum not bracketed")
    assert pk.pick(cells(dict(zip(GRID, (1.0, 2.6, 2.3, 2.1, 1.9)))))["status"].startswith("optimum not bracketed")


def test_ties_within_0_01_go_to_the_lower_lr_but_not_beyond_it():
    r = pk.pick(cells(dict(zip(GRID, (3.2, 2.6, 2.309, 2.30, 2.6)))))          # 3e-3 is 0.009 above the best (1e-2): tie, lower lr wins
    assert r["lr"] == 3e-3
    r = pk.pick(cells(dict(zip(GRID, (3.2, 2.6, 2.311, 2.30, 2.6)))))          # 0.011 above: not a tie
    assert r["lr"] == 1e-2


def test_a_failed_lr_is_ineligible_even_if_it_has_the_lowest_loss():
    r = pk.pick(cells(dict(zip(GRID, (3.2, 2.6, 2.3, 2.1, 2.6))), failed=(1e-2,)))
    assert r["lr"] == 3e-3 and r["failed_lrs"] == [1e-2] and r["status"] == "bracketed"


def test_no_eligible_lr():
    r = pk.pick(cells({1e-3: 2.0, 3e-3: 2.1}, failed=(1e-3, 3e-3)))
    assert r["lr"] is None and "not started" in r["status"]


def test_load_reads_loss_and_applies_the_scale_rule(tmp_path):
    for lr, loss, sc in ((1e-3, 2.5, 65536.0), (3e-3, 2.0, 0.5)):
        d = tmp_path / f"e5_mamba_lr{lr:g}_s0"
        d.mkdir()
        (d / "metrics.jsonl").write_text(json.dumps({"step": 50, "loss": 1.0, "grad_norm": 1.0, "loss_scale": sc}) + "\n")
        (d / "summary.json").write_text(json.dumps({"loss": loss}))
    runs = pk.load([tmp_path])
    assert runs["mamba"][1e-3]["failed"] is False and runs["mamba"][3e-3]["failed"] is True and runs["mamba"][3e-3]["val_loss"] == 2.0


def test_tie_boundary_is_inclusive():
    r = pk.pick(cells(dict(zip(GRID, (3.2, 2.6, 2.0 + pk.TIE, 2.0, 2.6)))))     # exactly TIE above the best: tied, lower lr wins
    assert r["lr"] == 3e-3


def test_a_failed_edge_lr_still_counts_as_the_edge_of_the_grid():
    r = pk.pick(cells(dict(zip(GRID, (3.2, 2.6, 2.3, 2.1, 1.0))), failed=(3e-2,)))   # 3e-2 failed: the healthy best 1e-2 is not an edge of the grid
    assert r["lr"] == 1e-2 and r["status"] == "bracketed" and r["failed_lrs"] == [3e-2]


def test_only_seed_0_runs_are_read(tmp_path):
    for s in (0, 1):
        d = tmp_path / f"e5_mamba_lr0.001_s{s}"
        d.mkdir()
        (d / "metrics.jsonl").write_text(json.dumps({"step": 50, "loss": 1.0, "grad_norm": 1.0, "loss_scale": 65536.0}) + "\n")
        (d / "summary.json").write_text(json.dumps({"loss": 2.0 + s}))
    assert pk.load([tmp_path])["mamba"][1e-3]["val_loss"] == 2.0
