"""Seeding and run logging."""
from __future__ import annotations

import csv
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .config import RunConfig, to_dict


def seed_everything(seed: int, deterministic: bool = False) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # seeds every CUDA device as well
    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=Path(__file__).parent, capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def environment() -> dict:
    """What a reader needs in order to trace a number back to the code that produced it."""
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }


class RunLogger:
    """Writes <out_dir>/<name>/{config.json, metrics.jsonl, metrics.csv}.

    metrics.jsonl is the source of truth: one flushed line per log() call, so a killed Kaggle
    session loses nothing. metrics.csv is derived from it on close(), when the full set of
    columns is known (train and eval rows log different keys).
    """

    def __init__(self, run: RunConfig, resume: bool = False, **configs):
        self.dir = Path(run.out_dir) / run.name
        exists = (self.dir / "metrics.jsonl").exists()
        if exists and not resume:
            raise FileExistsError(f"{self.dir} already holds a run; pick another name")
        self.dir.mkdir(parents=True, exist_ok=True)
        record = {"run": to_dict(run), **{k: to_dict(v) for k, v in configs.items()},
                  "env": environment()}
        # on resume keep the original config.json (it describes the run's start) and write this session's next to it
        cfg_path = self.dir / "config.json"
        if exists:
            cfg_path = self.dir / f"config.resume{len(list(self.dir.glob('config.resume*.json'))) + 1}.json"
        cfg_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        self._file = open(self.dir / "metrics.jsonl", "a" if resume else "w", encoding="utf-8", newline="\n")
        self._t0 = time.time() - (last_wall_s(self.dir / "metrics.jsonl") if resume else 0.0)   # wall_s keeps counting
        self._wandb = None
        if run.use_wandb:
            import wandb  # optional; not in requirements.txt
            self._wandb = wandb.init(project=run.wandb_project, name=run.name, config=record)

    def log(self, step: int, **metrics) -> None:
        metrics = {k: v.item() if isinstance(v, torch.Tensor) else v for k, v in metrics.items()}
        row = {"step": step, "wall_s": round(time.time() - self._t0, 3), **metrics}
        self._file.write(json.dumps(row) + "\n")
        self._file.flush()
        if self._wandb is not None:
            self._wandb.log(metrics, step=step)

    def close(self) -> None:
        if self._file.closed:
            return
        self._file.close()
        jsonl_to_csv(self.dir / "metrics.jsonl")
        if self._wandb is not None:
            self._wandb.finish()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def last_wall_s(path: Path) -> float:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return rows[-1].get("wall_s", 0.0) if rows else 0.0


def truncate_metrics(path: Path, max_step: int) -> None:
    """Keep only rows with step <= max_step. A run that died after its last checkpoint logged rows the resumed run will log again."""
    if not path.exists():
        return
    rows = [line for line in path.read_text(encoding="utf-8").splitlines() if line and json.loads(line)["step"] <= max_step]
    path.write_text("".join(r + "\n" for r in rows), encoding="utf-8", newline="\n")


def jsonl_to_csv(path: str | Path) -> Path:
    path = Path(path)
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    out = path.with_suffix(".csv")
    with open(out, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return out
