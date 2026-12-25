"""scripts/analyze_a19.py (the rule of Amendment 19b) and scripts/run_a19.py (the driver) in its fake mode."""
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_a19 as a


def make(root, cells, scale=None):
    """cells: {(model, lr): (seq_acc, token_acc)}; scale: {(model, lr): min loss scale}. Returns the decision."""
    root = pathlib.Path(root)
    root.mkdir(exist_ok=True)
    for (m, lr), (seq, tok) in cells.items():
        d = root / f"e4z_{m}_p16_lr{lr:g}_s0"
        d.mkdir()
        (d / "metrics.jsonl").write_text(json.dumps({"step": 100, "loss": 1.0, "grad_norm": 1.0, "loss_scale": (scale or {}).get((m, lr), 65536.0)}) + "\n")
        (d / "summary.json").write_text(json.dumps({"seq_acc": seq, "token_acc": tok, "steps": 90000}))
    return a.decide(a.load(root))


def tr(s1, s2, s3, tok=(0.5, 0.5, 0.5)):
    return {("transformer", lr): (s, t) for lr, s, t in zip((3e-4, 1e-3, 3e-3), (s1, s2, s3), tok)}


def test_no_learnable_rate_stops(tmp_path):
    r = make(tmp_path / "r", tr(0.0, 0.89, 0.5))
    assert r["decision"].startswith("report and stop") and r["transformer_learnable_lr"] is None and r["mamba_reading"] is None


def test_threshold_is_inclusive(tmp_path):
    r = make(tmp_path / "r", tr(0.0, 0.9, 0.5))
    assert r["transformer_learnable_lr"] == 1e-3 and r["mamba_reading"] == "not run"


def test_best_rate_by_sequence_then_token_accuracy_then_the_lower_rate(tmp_path):
    assert make(tmp_path / "a", tr(0.95, 0.99, 0.97))["transformer_learnable_lr"] == 1e-3
    assert make(tmp_path / "b", tr(0.99, 0.99, 0.95, tok=(0.8, 0.9, 1.0)))["transformer_learnable_lr"] == 1e-3
    assert make(tmp_path / "c", tr(1.0, 1.0, 1.0))["transformer_learnable_lr"] == 3e-4


def test_a_numerically_failed_run_never_counts(tmp_path):
    r = make(tmp_path / "r", tr(0.1, 0.99, 0.2), scale={("transformer", 1e-3): 0.5})
    assert r["transformer_learnable_lr"] is None and r["failed_runs"] == ["e4z_transformer_p16_lr0.001_s0"]


def test_health_from_the_job_record_overrides_the_scale_rule(tmp_path):
    make(tmp_path / "r", tr(0.1, 0.99, 0.2))
    runs = a.load(tmp_path / "r", {"e4z_transformer_p16_lr0.001_s0": {"failed": True, "reasons": ["non-finite parameters"]}})
    assert a.best_lr(runs) is None


def test_mamba_readings(tmp_path):
    base = tr(0.1, 0.95, 0.2)
    assert make(tmp_path / "a", {**base, ("mamba", 1e-3): (0.9, 0.99)})["mamba_reading"].startswith("Mamba >= 0.9")         # inclusive
    assert make(tmp_path / "b", {**base, ("mamba", 1e-3): (0.3, 0.6)})["mamba_reading"].startswith("Mamba < 0.9")
    assert make(tmp_path / "c", {**base, ("mamba", 1e-3): (0.99, 0.99)}, scale={("mamba", 1e-3): 0.1})["mamba_reading"].startswith("numerically failed")
    assert make(tmp_path / "d", {**base, ("mamba", 3e-3): (0.99, 0.99)})["mamba_reading"] == "not run"      # a Mamba run at another rate is not the one


def test_other_runs_are_ignored(tmp_path):
    root = tmp_path / "r"
    make(root, tr(0.1, 0.2, 0.3))
    for other in ("e4z_transformer_p4_lr0.001_s0", "e4z_transformer_p16_lr0.001_s1", "timing"):
        d = root / other
        d.mkdir()
        (d / "summary.json").write_text(json.dumps({"seq_acc": 1.0, "token_acc": 1.0, "steps": 1}))
        (d / "metrics.jsonl").write_text(json.dumps({"step": 1, "loss": 1.0, "grad_norm": 1.0, "loss_scale": 65536.0}) + "\n")
    assert a.best_lr(a.load(root)) is None and len(a.load(root)) == 3


def driver(tmp_path, acc, cap, seconds, extra_env=None, args=()):
    env = {**os.environ, "A19_FAKE_ACC": json.dumps(acc), "A19_FAKE_SECONDS": str(seconds), **(extra_env or {})}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_a19.py"), str(tmp_path / "runs"), str(tmp_path / "rec.json"), "--cap-s", str(cap), "--dry", "fake",
                        *args],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads((tmp_path / "rec.json").read_text())


def test_driver_runs_mamba_only_when_the_transformer_learns(tmp_path):
    rec = driver(tmp_path / "a", {"e4z_transformer_p16_lr0.003_s0": 0.95}, cap=1e9, seconds=10)
    assert [r["run"] for r in rec["runs"]] == ["e4z_transformer_p16_lr0.0003_s0", "e4z_transformer_p16_lr0.001_s0", "e4z_transformer_p16_lr0.003_s0",
                                               "e4z_mamba_p16_lr0.003_s0"]
    assert rec["timing"]["r"] == 1.0 and rec["estimates_s"] == {"transformer": 2146.2, "mamba": 2378.1}
    assert rec["used_s"] == 50.0 and rec["finished"]                     # timing + 4 runs, 10 s each
    rec = driver(tmp_path / "b", {}, cap=1e9, seconds=10)
    assert len(rec["runs"]) == 3 and rec["decision"]["decision"].startswith("report and stop")


def test_driver_budget_rule_counts_used_time(tmp_path):
    """cap 8,000 s, the timing run and each run 2,146 s: the second run projects 4,292 + 1.5 x 2,146.2 = 7,511 <= 8,000 and starts; the third
    projects 6,438 + 3,219 = 9,657 > 8,000 and is skipped (the timing run counts as used)."""
    tmp_path.mkdir(exist_ok=True)
    rec = driver(tmp_path, {}, cap=8000, seconds=2146)
    assert [r["run"] for r in rec["runs"]] == ["e4z_transformer_p16_lr0.0003_s0", "e4z_transformer_p16_lr0.001_s0"]
    assert rec["skipped"][0]["run"] == "e4z_transformer_p16_lr0.003_s0" and rec["skipped"][0]["projected_s"] > 8000


def test_driver_restart_continues_and_counts_the_cut_run(tmp_path):
    (tmp_path).mkdir(exist_ok=True)
    rec = {"runs": [{"run": "e4z_transformer_p16_lr0.0003_s0", "health": {"failed": False, "reasons": []}}], "used_s": 100.0, "skipped": [],
           "timing": {"r": 1.0}, "estimates_s": {"transformer": 2146.2, "mamba": 2378.1}, "in_progress": {"run": "e4z_transformer_p16_lr0.001_s0", "elapsed_s": 500.0}}
    (tmp_path / "rec.json").write_text(json.dumps(rec))
    out = driver(tmp_path, {}, cap=1e9, seconds=10)
    assert [r["run"] for r in out["runs"]] == ["e4z_transformer_p16_lr0.0003_s0", "e4z_transformer_p16_lr0.001_s0", "e4z_transformer_p16_lr0.003_s0"]
    assert out["used_s"] == 100.0 + 500.0 + 20.0 and out["lost"][0]["run"] == "e4z_transformer_p16_lr0.001_s0"


def test_driver_speed_ratio_is_measured_and_never_below_1(tmp_path):
    slow = driver(tmp_path / "a", {}, cap=1e9, seconds=1, extra_env={"A19_FAKE_SPEED": "1.5"})
    assert slow["timing"]["r"] == 1.5 and slow["estimates_s"] == {"transformer": 3219.3, "mamba": 3567.2}
    fast = driver(tmp_path / "b", {}, cap=1e9, seconds=1, extra_env={"A19_FAKE_SPEED": "0.5"})
    assert fast["timing"]["r"] == 1.0 and fast["estimates_s"]["transformer"] == 2146.2


KAGGLE = ("--lanes", "2", "--cap-kind", "wall")                 # Amendment 21a


def test_two_lanes_place_the_rates_and_mamba_as_amendment_21a(tmp_path):
    rec = driver(tmp_path, {"e4z_transformer_p16_lr0.001_s0": 0.95}, cap=1e9, seconds=10, args=KAGGLE)
    lanes = {r["run"]: r["lane"] for r in rec["runs"]}
    assert lanes == {"e4z_transformer_p16_lr0.0003_s0": 0, "e4z_transformer_p16_lr0.001_s0": 1, "e4z_transformer_p16_lr0.003_s0": 0,
                     "e4z_mamba_p16_lr0.001_s0": 0}
    assert rec["used_s"] == 50.0                                      # GPU seconds: timing + 4 runs
    assert rec["wall_s"] == 40.0                                      # wall-clock: timing, two runs at once, the third, then Mamba
    assert rec["cap_kind"] == "wall" and rec["lanes"] == 2 and rec["finished"]
    for run, g in lanes.items():                                      # each run saw only its own GPU
        assert json.loads((tmp_path / "runs" / run / "summary.json").read_text())["cuda_visible"] == str(g)


def test_wall_cap_counts_wall_clock_not_gpu_seconds(tmp_path):
    """Each run 2,146 s, cap 8,700 s. Two lanes: the third transformer run projects 2,146 + 2,146 + 3,219 = 7,511 <= 8,700 and starts (in GPU seconds it
    would be 6,438 + 3,219 = 9,657 and be skipped); Mamba then projects 2,146 + 4,292 + 1.5 x 2,378.1 = 10,005 > 8,700 and is skipped."""
    rec = driver(tmp_path / "a", {"e4z_transformer_p16_lr0.001_s0": 0.95}, cap=8700, seconds=2146, args=KAGGLE)
    assert sorted(r["run"] for r in rec["runs"]) == ["e4z_transformer_p16_lr0.0003_s0", "e4z_transformer_p16_lr0.001_s0", "e4z_transformer_p16_lr0.003_s0"]
    assert [s["run"] for s in rec["skipped"]] == ["e4z_mamba_p16_lr0.001_s0"] and abs(rec["skipped"][0]["projected_s"] - 10005.2) < 0.2
    gpu = driver(tmp_path / "b", {"e4z_transformer_p16_lr0.001_s0": 0.95}, cap=8700, seconds=2146, args=("--lanes", "2"))
    assert [s["run"] for s in gpu["skipped"]][0] == "e4z_transformer_p16_lr0.003_s0"


def test_wall_cap_lets_mamba_run_at_job_r_speed(tmp_path):
    """Runs at 1,000 s: the Mamba run projects 1,000 + 2,000 + 3,567 = 6,567 <= 8,700 and runs."""
    rec = driver(tmp_path, {"e4z_transformer_p16_lr0.003_s0": 0.95}, cap=8700, seconds=1000, args=KAGGLE)
    assert rec["runs"][-1]["run"] == "e4z_mamba_p16_lr0.003_s0" and rec["wall_s"] == 4000.0 and rec["skipped"] == []


def test_wall_cap_restart_counts_the_saved_wall_clock(tmp_path):
    tmp_path.mkdir(exist_ok=True)
    rec = {"runs": [], "used_s": 3000.0, "skipped": [], "wall_s": 6000.0, "timing": {"r": 1.0, "seconds": 50.0},
           "estimates_s": {"transformer": 2146.2, "mamba": 2378.1}, "in_progress": {"e4z_transformer_p16_lr0.0003_s0": 2900.0}}
    (tmp_path / "rec.json").write_text(json.dumps(rec))
    out = driver(tmp_path, {}, cap=8700, seconds=10, args=KAGGLE)    # 6,000 + 3,219 > 8,700: nothing starts
    assert out["runs"] == [] and len(out["skipped"]) == 3 and out["used_s"] == 5900.0 and out["lost"][0]["elapsed_s"] == 2900.0


def test_driver_started_as_a_script_can_import_the_kernel_module(tmp_path):
    """B21: on Kaggle the driver ran as `python scripts/run_a19.py` without PYTHONPATH, so `mamba` was not importable and the
    record said triton None. Same start here: a fresh process, another working directory, no PYTHONPATH."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    code = ("import runpy, sys; sys.argv = ['run_a19.py']; g = runpy.run_path(r'%s', run_name='not_main'); "
            "import importlib.util; print(importlib.util.find_spec('mamba') is not None)") % (ROOT / "scripts" / "run_a19.py")
    r = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "True"


def test_environment_records_triton_and_the_launch_setting(monkeypatch):
    import types
    import run_a19
    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__="9.9.9"))
    monkeypatch.setitem(sys.modules, "mamba.ssm_triton", types.SimpleNamespace(_launch_params=lambda n: (64, 16, 4)))
    monkeypatch.setenv("MAMBA_KERNEL_BD", "32")
    env = run_a19.environment()
    assert env["triton"] == "9.9.9" and env["kernel_launch_n16"] == (64, 16, 4)
    assert env["kernel_env"] == {"MAMBA_KERNEL_BD": "32", "MAMBA_KERNEL_WARPS16": os.environ.get("MAMBA_KERNEL_WARPS16")}


def test_environment_with_triton_but_no_kernel_module_raises(monkeypatch):
    """The silent path of B21: Triton present, the kernel module not importable. This must not record triton None."""
    import types
    import pytest
    import run_a19
    monkeypatch.setitem(sys.modules, "triton", types.SimpleNamespace(__version__="9.9.9"))
    monkeypatch.setitem(sys.modules, "mamba.ssm_triton", None)   # makes `from mamba.ssm_triton import ...` raise ImportError
    with pytest.raises(ImportError):
        run_a19.environment()


def test_environment_without_triton_records_none(monkeypatch):
    import run_a19
    monkeypatch.setitem(sys.modules, "triton", None)
    assert run_a19.environment()["triton"] is None
