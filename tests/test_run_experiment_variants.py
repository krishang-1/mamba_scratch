"""E3 variants of scripts/run_experiment.py (Amendment 7): each variant changes exactly the fields it names, run names of E1/E2a/E4 stay as in Job I/J, bad combinations are refused."""
import dataclasses
import json
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import run_experiment as rx
from mamba import MambaConfig


def test_every_variant_changes_only_its_own_fields():
    base = dataclasses.asdict(MambaConfig(d_model=64, n_layer=2, vocab_size=16, scan="fast"))
    for name, change in rx.VARIANTS.items():
        cfg = dataclasses.asdict(MambaConfig(d_model=64, n_layer=2, vocab_size=16, scan="fast", **change))
        assert {k for k in cfg if cfg[k] != base[k]} == set(change), name
    assert rx.VARIANTS == {"default": {}, "allfixed": dict(selective_delta=False, selective_B=False, selective_C=False), "nodelta": dict(selective_delta=False),
                           "noB": dict(selective_B=False), "noC": dict(selective_C=False), "noconv": dict(use_conv=False), "n1": dict(d_state=1), "n4": dict(d_state=4),
                           "narrow": dict(dt_min=0.01, dt_max=0.02), "zoh": dict(b_disc="zoh")}                 # Amendment 7c, value by value
    assert set(rx.VARIANTS) == {"default", "allfixed", "nodelta", "noB", "noC", "noconv", "n1", "n4", "narrow", "zoh"}


def run(tmp_path, *args):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiment.py"), *args, "--seed", "0", "--device", "cpu", "--scan", "fast", "--steps", "2", "--lengths", "256",
                           "--out", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)


def test_names_and_configs(tmp_path):
    assert run(tmp_path, "e2a", "--model", "mamba").returncode == 0                                   # Job J name, unchanged
    assert run(tmp_path, "e2a", "--model", "mamba", "--variant", "allfixed").returncode == 0
    assert run(tmp_path, "e3ih", "--model", "mamba", "--variant", "n1").returncode == 0
    assert run(tmp_path, "e3ih", "--model", "mamba").returncode == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(["e2a_mamba_lr0.001_s0", "e2a_mamba_allfixed_lr0.001_s0", "e3ih_mamba_n1_lr0.001_s0", "e3ih_mamba_default_lr0.001_s0"])
    m = json.loads((tmp_path / "e2a_mamba_allfixed_lr0.001_s0" / "config.json").read_text())["model"]
    assert (m["selective_delta"], m["selective_B"], m["selective_C"], m["use_conv"], m["d_state"]) == (False, False, False, True, 16)
    assert json.loads((tmp_path / "e3ih_mamba_n1_lr0.001_s0" / "config.json").read_text())["model"]["d_state"] == 1
    s = json.loads((tmp_path / "e3ih_mamba_default_lr0.001_s0" / "summary.json").read_text())
    assert s["variant"] == "default" and s["exp"] == "e3ih" and "acc_by_length" not in s and s["steps"] == 2          # e3ih has no length sweep


def test_variants_are_refused_for_the_transformer(tmp_path):
    assert run(tmp_path, "e2a", "--model", "transformer", "--variant", "zoh").returncode != 0
    assert run(tmp_path, "e3ih", "--model", "transformer").returncode != 0
    assert not list(tmp_path.iterdir())


def test_e3ih_settings_are_those_of_amendment_7():
    e = rx.EXPERIMENTS["e3ih"]
    assert (e["steps"], e["lr"], e["wd"]) == (25_000, 1e-3, 0.0) and (e["task"].seq_len, e["task"].vocab) == (256, 16)


def test_len_eval_adds_the_e1_length_evaluation_to_e3ih_only(tmp_path):
    """Amendment 14: e3ih trained exactly as option A, then evaluated by length as E1 (lengths.json, acc_by_length); refused for other experiments."""
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_experiment.py"), "e3ih", "--model", "mamba", "--variant", "nodelta", "--seed", "3", "--device", "cpu", "--scan", "fast",
                        "--steps", "2", "--len-eval", "--lengths", "64", "128", "--out", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stderr[-500:]
    d = tmp_path / "e3ih_mamba_nodelta_lr0.001_s3"                    # the option A run name, unchanged by the flag
    s = json.loads((d / "summary.json").read_text())
    lens = json.loads((d / "lengths.json").read_text())
    assert set(s["acc_by_length"]) == set(lens) == {"64", "128"} and all(v["n_seq"] >= 1000 for v in lens.values())
    assert s["acc_by_length"]["128"] == lens["128"]["seq_acc"] and s["steps"] == 2 and s["lr"] == 1e-3
    assert run(tmp_path / "x", "e2a", "--model", "mamba", "--len-eval").returncode != 0


def test_e4z_is_e4_in_the_zoology_format_with_pairs_4_and_16_only(tmp_path):
    """Amendment 17: same settings as e4 (Amendment 6a), only the task changes; the run name follows e4's pattern with the prefix e4z."""
    assert {k: v for k, v in rx.EXPERIMENTS["e4z"].items() if k != "make"} == {k: v for k, v in rx.EXPERIMENTS["e4"].items() if k != "make"}
    assert rx.EXPERIMENTS["e4z"]["make"].__name__ == "zoology_mqar_batch"
    assert run(tmp_path, "e4z", "--model", "transformer", "--pairs", "8").returncode != 0
    r = run(tmp_path, "e4z", "--model", "mamba", "--pairs", "16")
    assert r.returncode == 0, r.stderr[-500:]
    assert [p.name for p in tmp_path.iterdir()] == ["e4z_mamba_p16_lr0.001_s0"]
    c = json.loads((tmp_path / "e4z_mamba_p16_lr0.001_s0" / "config.json").read_text())
    s = json.loads((tmp_path / "e4z_mamba_p16_lr0.001_s0" / "summary.json").read_text())
    assert c["model"]["vocab_size"] == 65 and s["pairs"] == 16 and s["exp"] == "e4z" and s["eval_sequences"] == 1024


def test_e4z_at_64_pairs_uses_64_keys_and_values(tmp_path):
    """Amendment 22a: 64 pairs need 64 distinct keys, so 64 keys and 64 values (vocabulary 129) at 64 pairs only; 4 and 16 pairs keep 32 and 32."""
    assert run(tmp_path / "x", "e4z", "--model", "transformer", "--pairs", "32").returncode != 0
    r = run(tmp_path, "e4z", "--model", "transformer", "--pairs", "64", "--lr", "3e-3")
    assert r.returncode == 0, r.stderr[-500:]
    d = tmp_path / "e4z_transformer_p64_lr0.003_s0"
    c, s = json.loads((d / "config.json").read_text()), json.loads((d / "summary.json").read_text())
    assert c["model"]["vocab_size"] == 129 and s["pairs"] == 64 and s["lr"] == 3e-3
