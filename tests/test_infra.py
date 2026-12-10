import csv
import json

import pytest
import torch

from mamba import MambaConfig, RunConfig
from mamba.utils import RunLogger, seed_everything


@pytest.mark.parametrize("bad", [
    {"d_state": 0}, {"dt_min": 0.0}, {"dt_min": 0.2, "dt_max": 0.1}, {"b_disc": "tustin"},
    {"dt_rank": 0},
])
def test_config_rejects_bad_values(bad):
    with pytest.raises(ValueError):
        MambaConfig(**bad)


def test_dt_rank_default_rounds_up():
    assert MambaConfig(d_model=17).resolved_dt_rank == 2


def test_seeding_is_repeatable():
    seed_everything(3)
    a = torch.rand(4)
    seed_everything(3)
    assert torch.equal(a, torch.rand(4))


def test_logger_round_trip(tmp_path):
    run = RunConfig(name="r", out_dir=str(tmp_path))
    with RunLogger(run, model=MambaConfig.tiny()) as log:
        log.log(1, loss=torch.tensor(2.5))
        # Flushed per row, so a killed session keeps what it logged.
        assert len((tmp_path / "r" / "metrics.jsonl").read_text().splitlines()) == 1
        log.log(2, loss=2.0, val_loss=2.2)
    config = json.loads((tmp_path / "r" / "config.json").read_text())
    assert config["model"]["d_state"] == 4 and "git_commit" in config["env"]
    with open(tmp_path / "r" / "metrics.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["loss"] for r in rows] == ["2.5", "2.0"]
    assert [r["val_loss"] for r in rows] == ["", "2.2"]


def test_logger_refuses_to_overwrite_a_run(tmp_path):
    run = RunConfig(name="r", out_dir=str(tmp_path))
    RunLogger(run).close()
    with pytest.raises(FileExistsError):
        RunLogger(run)
