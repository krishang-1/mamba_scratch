"""scripts/sweep_ssd_tiles.py with a fake benchmark and fake test runs: the pick rule (faster than the default's better run in every cell,
ordered by geometric mean, at most 3 tested, first with 38 passed and 0 failed), failed settings, and the budget."""
import json
import pathlib
import subprocess
import sys
import types

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import sweep_ssd_tiles as sw

CELLS = [(p, n, l) for p in ("fwd", "fwd+bwd") for n in (16, 64) for l in (256, 1024, 4096)]


def fake(monkeypatch, speed, tests=None, crash=(), default_last=1.0):
    """speed: {setting: time multiplier vs 1.0} (default 1.0; default_last for the default's second run); tests: {setting: (passed, failed)}."""
    seen = {"default": 0, "tests": []}

    def run(cmd, cwd, env, capture_output, text):
        s = (int(env["MAMBA_SSD_TILE_Q"]), int(env["MAMBA_SSD_TILE_P"]), int(env["MAMBA_SSD_WARPS"]))
        if "pytest" in cmd:
            seen["tests"].append(s)
            p, f = (tests or {}).get(s, (38, 0))
            return types.SimpleNamespace(returncode=1 if f else 0, stdout=f"{p} passed" + (f", {f} failed" if f else "") + ", 1 skipped in 9.0s", stderr="")
        if s in crash:
            return types.SimpleNamespace(returncode=1, stdout="", stderr="triton.runtime.errors.OutOfResources: out of resource: shared memory")
        if s == sw.DEFAULT:
            seen["default"] += 1
        m = speed.get(s, 1.1)
        if s == sw.DEFAULT and seen["default"] == 2:
            m = default_last
        mult = m if isinstance(m, dict) else {c: m for c in CELLS}
        rows = [{"backend": "ssd_kernel", "pass": c[0], "n": c[1], "l": c[2], "median_ms": mult.get(c, 1.0)} for c in CELLS]
        pathlib.Path(cmd[2]).write_text(json.dumps({"rows": rows}))
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(sw.subprocess, "run", run)
    return seen


def test_picks_the_fastest_candidate_that_passes(tmp_path, monkeypatch):
    seen = fake(monkeypatch, {(16, 32, 4): 0.8, (32, 64, 4): 0.7, (64, 64, 8): 0.9, (16, 16, 2): 0.95}, tests={(32, 64, 4): (37, 1)})
    res = sw.main(tmp_path, 1e9)
    assert res["candidates"] == [[32, 64, 4], [16, 32, 4], [64, 64, 8]]                 # ordered, at most 3
    assert seen["tests"] == [(32, 64, 4), (16, 32, 4)] and res["pick"] == [16, 32, 4]   # the first fails a test; the next passes
    assert len(res["order"]) == 28 and res["default_runs"] == 2


def test_must_beat_the_better_default_run_in_every_cell(tmp_path, monkeypatch):
    one_slow = {c: 0.5 for c in CELLS}
    one_slow[("fwd+bwd", 64, 4096)] = 1.0                                               # equal in one cell: not faster
    fake(monkeypatch, {(16, 32, 4): one_slow, (32, 64, 4): 0.9}, default_last=0.85)    # the default's second run is faster than 0.9
    res = sw.main(tmp_path, 1e9)
    assert res["candidates"] == [] and res["pick"] is None and res["why"].startswith("no setting faster")


def test_failed_settings_are_recorded_and_skipped(tmp_path, monkeypatch):
    fake(monkeypatch, {(64, 64, 8): 0.5, (64, 32, 4): 0.9}, crash={(64, 64, 8)})
    res = sw.main(tmp_path, 1e9)
    assert res["settings"]["64_64_8"]["ran"] is False and "OutOfResources" in res["settings"]["64_64_8"]["tail"]
    assert res["pick"] == [64, 32, 4]


def test_counts_from_the_pytest_summary():
    assert sw.test_counts("=== 38 passed, 1 skipped in 12.3s ===") == (38, 0) and sw.test_counts("37 passed, 1 failed") == (37, 1) and sw.test_counts("") == (0, 0)


def test_budget_stops_before_a_setting_that_could_not_finish(tmp_path, monkeypatch):
    fake(monkeypatch, {})
    res = sw.main(tmp_path, 1.5 * sw.FIRST_EST - 1)                                      # not even the first setting fits
    assert res["budget_stop"]["index"] == 0 and res["pick"] is None
