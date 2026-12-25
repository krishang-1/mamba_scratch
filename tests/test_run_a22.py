"""scripts/run_a22.py (the Amendment 22 driver) in its fake mode: order, GPU placement, the budget rule, the probe and restarts."""
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
M16, T16 = 2194.2, 2022.4                       # a19's measured times, the driver's 16-pair estimates


def driver(tmp_path, cap, seconds, ratio=1.0, acc=None):
    env = {**os.environ, "A22_FAKE_SECONDS": str(seconds), "A22_FAKE_RATIO": str(ratio), "A22_FAKE_ACC": json.dumps(acc or {})}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_a22.py"), str(tmp_path / "runs"), str(tmp_path / "rec.json"), "--cap-s", str(cap),
                        "--dry", "fake"], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads((tmp_path / "rec.json").read_text())


def runs(rec):
    return [(r["model"], r["pairs"], r["seed"]) for r in rec["runs"]]


def test_everything_runs_in_order_with_mamba_on_gpu_0_and_the_transformer_on_gpu_1(tmp_path):
    rec = driver(tmp_path, cap=1e9, seconds=10)
    assert runs(rec) == [(m, p, s) for p in (16, 64) for s in (1, 2, 3) for m in ("mamba", "transformer")]
    for r in rec["runs"]:
        vis = json.loads((tmp_path / "runs" / r["run"] / "summary.json").read_text())["cuda_visible"]
        assert vis == {"mamba": "0", "transformer": "1"}[r["model"]] and r["lane"] == int(vis)
        assert r["run"] == f"e4z_{r['model']}_p{r['pairs']}_lr0.003_s{r['seed']}" and not r["health"]["failed"]
    assert rec["not_run"] == [] and rec["wall_s"] == 70.0          # 6 pairs and the probe, 10 s each on the fake clock
    assert rec["estimates_s"] == {"16": {"mamba": M16, "transformer": T16}, "64": {"mamba": M16, "transformer": T16}}


def test_probe_ratio_scales_the_64_pair_estimates_and_never_lowers_them(tmp_path):
    rec = driver(tmp_path / "a", cap=1e9, seconds=10, ratio=2.0)
    assert rec["estimates_s"]["64"] == {"mamba": round(2 * M16, 1), "transformer": round(2 * T16, 1)}
    assert rec["probe"]["mamba"]["ratio"] == 2.0 and rec["probe"]["mamba"]["wall_s_at_step"] == 2 * 56.687 * 20 / 2000
    rec = driver(tmp_path / "b", cap=1e9, seconds=10, ratio=0.5)
    assert rec["estimates_s"]["64"] == {"mamba": M16, "transformer": T16}


def test_budget_rule_stops_the_queue_at_the_first_pair_that_does_not_fit(tmp_path):
    """Pairs of 2,000 s: pair 2 projects 2,000 + 1.5 x 2,194.2 = 5,291.3 <= 6,000 and runs; pair 3 projects 4,000 + 3,291.3 = 7,291.3 > 6,000:
    not run, so the 16-pair arm is incomplete and no probe and no 64-pair run starts."""
    rec = driver(tmp_path, cap=6000, seconds=2000)
    assert runs(rec) == [(m, 16, s) for s in (1, 2) for m in ("mamba", "transformer")]
    assert rec["not_run"][0] == {"pairs": 16, "seed": 3, "reason": "budget rule", "projected_s": 7291.3}
    assert {"pairs": 64, "seed": None, "reason": "the 16-pair arm did not finish"} in rec["not_run"]
    assert "probe" not in rec and [x["seed"] for x in rec["not_run"] if x["pairs"] == 64] == [None, 1, 2, 3]


def test_the_boundary_is_inclusive(tmp_path):
    rec = driver(tmp_path, cap=2000 + 1.5 * M16, seconds=2000)          # pair 2 projects exactly the cap
    assert [r["seed"] for r in rec["runs"]] == [1, 1, 2, 2]


def test_probe_needs_room_for_itself_and_one_pair(tmp_path):
    """After the 16-pair arm (6,000 s) the probe projects 6,000 + 1.5 x (60 + 2,194.2) = 9,381.3: cap 9,381 stops it, 9,382 lets it run; then the
    64-pair pair 1 projects 8,000 + 3,291.3 = 11,291.3 > 9,382 and is not run."""
    rec = driver(tmp_path / "a", cap=9381, seconds=2000)
    assert len(rec["runs"]) == 6 and "probe" not in rec
    assert rec["not_run"][0] == {"pairs": 64, "seed": None, "reason": "budget rule (probe)", "projected_s": 9381.3}
    rec = driver(tmp_path / "b", cap=9382, seconds=2000)
    assert len(rec["runs"]) == 6 and "probe" in rec and rec["not_run"][0]["projected_s"] == 11291.3
    assert [x["seed"] for x in rec["not_run"]] == [1, 2, 3]


def test_64_pair_pairs_are_checked_with_the_probe_estimates(tmp_path):
    """Ratio 2: the 64-pair Mamba estimate is 4,388.4, so after 8,000 s pair 1 projects 8,000 + 6,582.6 = 14,582.6."""
    rec = driver(tmp_path / "a", cap=14582, seconds=2000, ratio=2.0)
    assert len(rec["runs"]) == 6 and rec["not_run"][0]["projected_s"] == 14582.6
    rec = driver(tmp_path / "b", cap=14583, seconds=2000, ratio=2.0)
    assert runs(rec)[6:] == [("mamba", 64, 1), ("transformer", 64, 1)]


def test_restart_continues_runs_only_the_unfinished_half_and_counts_the_saved_wall_clock(tmp_path):
    rec = driver(tmp_path, cap=1e9, seconds=10)
    cut = dict(rec)
    cut["runs"] = [r for r in rec["runs"] if (r["pairs"], r["seed"]) < (16, 2)] + [rec["runs"][3]]   # pair 2: only the transformer finished
    cut["not_run"], cut["in_progress"], cut["wall_s"] = [], {"e4z_mamba_p16_lr0.003_s2": 500.0}, 1000.0
    for k in ("probe",):
        cut.pop(k)
    cut["estimates_s"] = {"16": rec["estimates_s"]["16"]}
    (tmp_path / "rec.json").write_text(json.dumps(cut))
    rec2 = driver(tmp_path, cap=1e9, seconds=10)
    assert runs(rec2) == runs(cut) + [("mamba", 16, 2)] + [(m, 16, 3) for m in ("mamba", "transformer")] + [(m, 64, s) for s in (1, 2, 3) for m in ("mamba", "transformer")]
    assert rec2["lost"] == [{"run": "e4z_mamba_p16_lr0.003_s2", "elapsed_s": 500.0}]
    assert rec2["wall_s"] == 1000.0 + 60.0                               # the saved wall-clock, then 2 pairs, the probe, 3 pairs at 10 s


def test_a_crashed_run_is_recorded_as_failed(tmp_path):
    rec = driver(tmp_path, cap=1e9, seconds=10)
    (tmp_path / "runs" / "e4z_mamba_p16_lr0.003_s1" / "summary.json").unlink()
    sys.path.insert(0, str(ROOT / "scripts"))
    import run_a22
    job = run_a22.Job(tmp_path / "runs", tmp_path / "rec2.json", 1e9, "fake")
    assert job.health("e4z_mamba_p16_lr0.003_s1")["failed"] is True
    assert job.health("e4z_transformer_p16_lr0.003_s1")["failed"] is False
