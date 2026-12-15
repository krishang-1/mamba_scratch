import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_rerun as ar

LENS = (256, 512, 1024, 2048, 4096, 8192, 16384)


def e1_run(acc_by_len):
    return {"summary": {}, "lengths": {str(L): {"seq_acc": a, "loss": 0.1} for L, a in zip(LENS, acc_by_len)}}


def e1_cells(mamba_acc, transformer_acc, lr=2e-4):
    flat = lambda a: [a] * len(LENS)
    return {("e1", "mamba", lr): {s: e1_run(flat(mamba_acc[s])) for s in range(3)},
            ("e1", "transformer", lr): {s: e1_run(flat(transformer_acc[s])) for s in range(3)}}


def e2a_cells(mamba, transformer):
    mk = lambda v: {"summary": {"seq_acc": v, "token_acc": v, "eval_sequences": 1024}, "lengths": None}
    return {("e2a", "mamba", 1e-3): {s: mk(mamba[s]) for s in range(3)}, ("e2a", "transformer", 1e-3): {s: mk(transformer[s]) for s in range(3)}}


def hl(name, failed):
    return {name: {"numerically_failed": failed}}


def healthy_all(runs):
    return {f"{e}_{m}_lr{lr:g}_s{s}": {"numerically_failed": False} for (e, m, lr), seeds in runs.items() for s in seeds}


def run(runs, failed=()):
    h = healthy_all(runs)
    for k in failed:
        h[k] = {"numerically_failed": True}
    mam = {k: v for k, v in runs.items() if k[1] == "mamba"}
    res, _, _ = ar.analyse(mam, {k: v for k, v in runs.items() if k[1] == "transformer"}, {k: v for k, v in h.items() if "_mamba_" in k}, h)
    return res


def test_all_healthy_gives_the_literal_verdicts():
    runs = {**e1_cells([0.95, 0.96, 0.97], [0.1, 0.1, 0.1]), **e2a_cells([1.0, 1.0, 1.0], [0.9, 0.9, 0.9])}
    runs[("e1", "mamba", 2e-4)] = {s: e1_run([1.0, 1.0, 1.0, 1.0, v, 1.0, 1.0]) for s, v in enumerate([0.95, 0.96, 0.97])}
    res = run(runs)
    assert res["C1"] == "supported" and res["C1_literal"]["verdict"] == "supported"
    assert res["C2"].startswith("necessary condition of C2 met")


def test_one_failed_mamba_seed_makes_c1_and_c2_not_assessable_and_keeps_the_literal_output():
    runs = {**e1_cells([0.95, 0.96, 0.05], [0.1, 0.1, 0.1]), **e2a_cells([1.0, 1.0, 0.0], [0.9, 0.9, 0.9])}
    res = run(runs, failed=["e1_mamba_lr0.0002_s2", "e2a_mamba_lr0.001_s2"])
    assert res["C1"] == "not assessable: numerical failure in 1 of 3 seeds (literal output of the criterion: against)"
    assert res["C2"].startswith("not assessable: numerical failure in 1 of 3 seeds (literal output of the criterion: not resolved")


def test_a_failure_in_another_cell_or_the_other_experiment_does_not_gate():
    runs = {**e1_cells([1.0, 1.0, 1.0], [0.1, 0.1, 0.1]), **e2a_cells([1.0, 1.0, 1.0], [0.9, 0.9, 0.9])}
    runs[("e1", "mamba", 1e-3)] = {s: e1_run([0.05] * len(LENS)) for s in range(3)}            # a worse lr cell, with a failed seed
    res = run(runs, failed=["e1_mamba_lr0.001_s0", "e2a_mamba_lr0.001_s1"])
    assert res["better_lr"]["mamba"] == 2e-4 and res["C1"] == "supported"                       # the E1 cell chosen is healthy
    assert res["C2"].startswith("not assessable")                                               # the E2a failure gates C2 only


def test_a_failed_transformer_seed_gates_c1_too():
    runs = {**e1_cells([1.0, 1.0, 1.0], [0.1, 0.1, 0.1]), **e2a_cells([1.0, 1.0, 1.0], [0.9, 0.9, 0.9])}
    assert run(runs, failed=["e1_transformer_lr0.0002_s1"])["C1"].endswith("[transformer cell]")


def test_missing_seeds_are_not_assessable():
    runs = {**e1_cells([1.0, 1.0, 1.0], [0.1, 0.1, 0.1]), **e2a_cells([1.0, 1.0, 1.0], [0.9, 0.9, 0.9])}
    del runs[("e2a", "mamba", 1e-3)][2]
    h = healthy_all(runs)
    assert ar.gate("x", *ar.cell_health(h, "e2a", "mamba", 1e-3)) == "not assessable: only 2 of 3 seeds ran"


def test_cell_health_counts_only_its_own_cell():
    h = {"e1_mamba_lr0.0002_s0": {"numerically_failed": True}, "e1_mamba_lr0.0002_s1": {"numerically_failed": False}, "e1_mamba_lr0.001_s0": {"numerically_failed": True},
         "e2a_mamba_lr0.001_s0": {"numerically_failed": True}, "e1_transformer_lr0.0002_s0": {"numerically_failed": True}}
    assert ar.cell_health(h, "e1", "mamba", 2e-4) == (2, 1)
    assert ar.cell_health(h, "e1", "mamba", 1e-3) == (1, 1)
    assert ar.cell_health(h, "e2a", "mamba", 1e-3) == (1, 1)
    assert ar.cell_health(h, "e1", "transformer", 2e-4) == (1, 1)
