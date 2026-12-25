"""scripts/run_a23.py in fake mode: queue order, GPU placement, K runs per GPU, the budget rule over sessions, the deadline, cut, lost and
crashed runs, and resuming in a later session."""
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_a23 as ra

EST = {m: {"1": 1.0, "2": 1.0, "3": 1.0} for m in ("mamba", "transformer")}


def flat(x):
    return {m: {str(c): x for c in (1, 2, 3)} for m in ("mamba", "transformer")}


def drive(tmp_path, monkeypatch, n=3, k=1, est=EST, cap=1e9, session=1e9, deadline=None, secs=0.3, acc=None, rc=None):
    monkeypatch.setenv("A23_FAKE_SECONDS", str(secs))
    monkeypatch.setenv("A23_FAKE_ACC", json.dumps(acc or {}))
    monkeypatch.setenv("A23_FAKE_RC", json.dumps(rc or {}))
    monkeypatch.setattr(ra.run_a22, "environment", lambda: {"fake": True})
    d = ra.Driver(tmp_path / "runs", tmp_path / "rec.json", n, k, est, cap, session, deadline, "fake")
    d.main()
    return json.loads((tmp_path / "rec.json").read_text())


def summaries(tmp_path):
    return {p.parent.name: json.loads(p.read_text()) for p in (tmp_path / "runs").glob("*/summary.json")}


def test_queue_is_interleaved_from_seed_4():
    assert ra.queue(3) == [("mamba", 4), ("transformer", 4), ("mamba", 5), ("transformer", 5), ("mamba", 6), ("transformer", 6)]


def test_every_run_done_on_its_models_gpu_with_k_at_a_time(tmp_path, monkeypatch):
    rec = drive(tmp_path, monkeypatch, n=4, k=2, secs=0.6)
    s = summaries(tmp_path)
    assert sorted(s) == sorted(ra.name(m, x) for m, x in ra.queue(4)) and all(r["status"] == "done" for r in rec["runs"].values())
    assert all(v["cuda_visible"] == ("0" if "mamba" in k else "1") for k, v in s.items())
    for m in ra.MODELS:                                              # at most k of a model at once, and k reached
        iv = sorted((v["t0"], v["t1"]) for k, v in s.items() if m in k)
        most = max(sum(1 for a, b in iv if a <= t < b) for t, _ in iv)
        assert most == 2
    assert all(r["health"]["failed"] is False for r in rec["runs"].values()) and len(rec["sessions"]) == 1


def test_budget_rule_stops_the_queue_at_the_first_run_that_does_not_fit(tmp_path, monkeypatch):
    # est 1 s each (1.5 s worst case), runs take 0.3 s, k = 1: M4 and T4 start at about 0 (projected 1.5 s), M5 and T5 at about 0.3 (1.8 s)
    rec = drive(tmp_path, monkeypatch, n=4, k=1, cap=2.0)
    stop = rec["sessions"][0]["budget_stop"]
    assert stop is not None and "budget rule" in stop["why"]
    started = rec["sessions"][0]["started"]
    assert started[:4] == [ra.name("mamba", 4), ra.name("transformer", 4), ra.name("mamba", 5), ra.name("transformer", 5)] or len(started) >= 2
    assert ra.name("mamba", 7) not in started and ra.name("transformer", 7) not in started        # nothing after the stop
    assert stop["run"] not in started


def test_boundary_is_inclusive_and_the_estimate_is_worst_case_1p5(tmp_path, monkeypatch):
    d = ra.Driver(tmp_path / "r", tmp_path / "rec.json", 1, 1, flat(10.0), 15.0, 1e9, None, "fake")
    monkeypatch.setattr(d, "wall", lambda: 0.0)                      # exact equality: 0 + 0 + 1.5 x 10 = 15.0 is allowed
    assert d.check("mamba", 4)[0]
    d2 = ra.Driver(tmp_path / "r2", tmp_path / "rec2.json", 1, 1, flat(10.0), 14.9, 1e9, None, "fake")
    assert not d2.check("mamba", 4)[0]


def test_deadline_stops_starting_and_the_next_session_resumes_and_counts_the_first(tmp_path, monkeypatch):
    rec = drive(tmp_path, monkeypatch, n=3, k=1, session=0.5, secs=1.5)  # the deadline passes while M4 and T4 run
    s1 = rec["sessions"][0]
    assert s1["budget_stop"]["why"] == "deadline" and len(summaries(tmp_path)) == 2
    rec = drive(tmp_path, monkeypatch, n=3, k=1)
    assert len(rec["sessions"]) == 2 and len(summaries(tmp_path)) == 6
    assert set(rec["sessions"][1]["started"]) == {ra.name(m, s) for m, s in ra.queue(3)[2:]}          # finished runs are not redone
    d = ra.Driver(tmp_path / "runs", tmp_path / "rec.json", 3, 1, EST, 1e9, 1e9, None, "fake")
    assert abs(d.prev_charge - sum(x["wall_s"] + ra.SESSION_ALLOW_S for x in rec["sessions"][:2])) < 1e-6


def test_prev_sessions_count_against_the_total_cap(tmp_path, monkeypatch):
    (tmp_path / "rec.json").write_text(json.dumps({"runs": {}, "sessions": [{"wall_s": 1000.0, "started": []}]}))
    d = ra.Driver(tmp_path / "runs", tmp_path / "rec.json", 1, 1, flat(100.0), 1000 + ra.SESSION_ALLOW_S + 150.5, 1e9, None, "fake")
    assert d.check("mamba", 4)[0]
    d = ra.Driver(tmp_path / "runs", tmp_path / "rec.json", 1, 1, flat(100.0), 1000 + ra.SESSION_ALLOW_S + 149.0, 1e9, None, "fake")
    assert not d.check("mamba", 4)[0]


def test_cut_runs_resume_lost_runs_resume_crashed_runs_are_not_rerun(tmp_path, monkeypatch):
    rec = drive(tmp_path, monkeypatch, n=2, k=1, rc={ra.name("mamba", 4): 3, ra.name("transformer", 4): 1})
    assert rec["runs"][ra.name("mamba", 4)]["status"] == "cut" and rec["runs"][ra.name("transformer", 4)]["status"] == "crashed"
    assert rec["runs"][ra.name("transformer", 4)]["health"]["failed"]
    rec["runs"][ra.name("mamba", 5)]["status"] = "running"                    # as if the session had been killed while it ran
    (tmp_path / "rec.json").write_text(json.dumps(rec))
    rec = drive(tmp_path, monkeypatch, n=2, k=1)
    assert set(rec["sessions"][1]["started"]) == {ra.name("mamba", 4), ra.name("mamba", 5)}
    assert rec["runs"][ra.name("mamba", 4)]["status"] == "done" and rec["runs"][ra.name("transformer", 4)]["status"] == "crashed"
    assert rec["runs"][ra.name("mamba", 4)]["sessions"] == [0, 1]


def test_estimate_uses_the_concurrency_a_run_can_reach(tmp_path):
    est = {m: {"1": 10.0, "2": 20.0, "3": 30.0} for m in ("mamba", "transformer")}
    # 2 Mamba runs in the queue, K = 3: at most 2 share GPU 0, so the estimate at 2 applies: 1.5 x 20 = 30
    assert ra.Driver(tmp_path / "a", tmp_path / "a.json", 2, 3, est, 30.0 + 0.05, 1e9, None, "fake").check("mamba", 4)[0]
    assert not ra.Driver(tmp_path / "b", tmp_path / "b.json", 2, 3, est, 29.9, 1e9, None, "fake").check("mamba", 4)[0]
    # 5 in the queue: capped at K = 3 (1.5 x 30 = 45)
    assert not ra.Driver(tmp_path / "c", tmp_path / "c.json", 5, 3, est, 44.9, 1e9, None, "fake").check("mamba", 4)[0]
    # finished runs no longer count: 4 of 5 Mamba runs done, the last alone on its GPU (1.5 x 10 = 15)
    rec = {"runs": {ra.name("mamba", s): {"status": "done"} for s in (4, 5, 6, 7)}, "sessions": []}
    (tmp_path / "d.json").write_text(__import__("json").dumps(rec))
    assert ra.Driver(tmp_path / "d", tmp_path / "d.json", 5, 3, est, 15.0 + 0.05, 1e9, None, "fake").check("mamba", 8)[0]
