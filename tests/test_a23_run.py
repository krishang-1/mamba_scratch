"""scripts/a23_run.py: the early-stop rule of Amendment 23, the checkpoint-bounded count of check evals, and that a chunked, cut and
resumed run is the same computation as run_experiment.py e4z at the same settings (CPU, the fast scan, a few steps)."""
import json
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import a23_run as ar

KW = dict(device="cpu", scan="fast")


def test_early_stop_needs_two_consecutive_check_evals_at_0p99_or_above():
    assert ar.early_stop([0.99, 0.99]) and ar.early_stop([0.0, 0.5, 0.991, 1.0])
    assert not ar.early_stop([0.995]) and not ar.early_stop([0.99, 0.98, 0.99]) and not ar.early_stop([])
    assert not ar.early_stop([1.0, 0.989]) and not ar.early_stop([0.9899, 1.0])


def test_check_evals_after_the_checkpoint_step_are_not_counted(tmp_path):
    lines = [{"step": 20, "eval_seq_acc": 0.5}, {"step": 20, "loss": 1.0}, {"step": 40, "eval_seq_acc": 0.99}, {"step": 60, "eval_seq_acc": 1.0}]
    (tmp_path / "metrics.jsonl").write_text("\n".join(map(json.dumps, lines)) + "\n")
    assert ar.check_accs(tmp_path, 40) == [0.5, 0.99] and ar.check_accs(tmp_path, 60) == [0.5, 0.99, 1.0] and ar.check_accs(tmp_path / "x", 0) == []


def summary(d, model, seed):
    return json.loads((pathlib.Path(d) / ar.name(model, seed) / "summary.json").read_text())


def test_a_cut_and_resumed_chunked_run_matches_run_experiment(tmp_path, monkeypatch):
    """Model, data, optimiser and schedule are run_experiment's: with no early stop, the scored eval after 40 steps is identical."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "e4z", "--model", "transformer", "--pairs", "16", "--lr", "3e-3",
                        "--seed", "7", "--steps", "40", "--out", str(tmp_path / "rx"), "--device", "cpu", "--scan", "fast"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-500:]
    ref = summary(tmp_path / "rx", "transformer", 7)
    real = ar.train
    calls = []

    def killed_after_one_chunk(*a, **k):                              # a session dying after the first chunk's checkpoint
        calls.append(k["stop_at"])
        out = real(*a, **k)
        if len(calls) == 1:
            raise KeyboardInterrupt
        return out
    monkeypatch.setattr(ar, "train", killed_after_one_chunk)
    with pytest.raises(KeyboardInterrupt):
        ar.main("transformer", 7, tmp_path / "a23", steps=40, chunk=20, **KW)
    assert not (tmp_path / "a23" / ar.name("transformer", 7) / "summary.json").exists()
    assert ar.main("transformer", 7, tmp_path / "a23", steps=40, chunk=20, **KW) == 0
    assert calls == [20, 40]                                         # the resumed process starts at the checkpoint, not at step 0
    s = summary(tmp_path / "a23", "transformer", 7)
    assert {k: s[k] for k in ("loss", "token_acc", "seq_acc")} == {k: ref[k] for k in ("loss", "token_acc", "seq_acc")}
    assert s["steps_done"] == 40 and s["early_stopped_at"] is None and s["eval_sequences"] == 1024 and s["check_sequences"] == 256 and len(s["check_seq_acc"]) == 2
    pos = [json.loads(l) for l in open(tmp_path / "a23" / ar.name("transformer", 7) / "positions.jsonl")]
    assert [p["step"] for p in pos] == [40]                          # the kill came before step 20's diagnostics line: missing, not wrong


def test_early_stop_ends_the_run_and_a_finished_run_is_not_redone(tmp_path, monkeypatch):
    monkeypatch.setattr(ar, "STOP_AT", 0.0)                          # every check eval passes: stop after the second chunk
    assert ar.main("transformer", 3, tmp_path, steps=60, chunk=20, **KW) == 0
    s = summary(tmp_path, "transformer", 3)
    assert s["early_stopped_at"] == 40 and s["steps_done"] == 40 and len(s["check_seq_acc"]) == 2
    pos = [json.loads(l) for l in open(tmp_path / ar.name("transformer", 3) / "positions.jsonl")]
    assert [p["step"] for p in pos] == [20, 40] and all(0 <= r <= n and n > 0 for p in pos for r, n in p["right_n"].values())
    assert sum(n for _, n in pos[0]["right_n"].values()) == 256 * 16                       # every query of every check sequence, once
    assert ar.main("transformer", 3, tmp_path, steps=60, chunk=20, **KW) == 0 and summary(tmp_path, "transformer", 3) == s


def test_deadline_cuts_before_a_chunk_that_could_not_finish(tmp_path):
    import time
    assert ar.main("transformer", 3, tmp_path, deadline=time.time() + 100, steps=40, chunk=20, **KW) == ar.CUT     # 1.5 x 300 s > 100 s
    assert not (tmp_path / ar.name("transformer", 3) / "summary.json").exists()
