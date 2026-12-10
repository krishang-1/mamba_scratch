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

    def __init__(self, run: RunConfig, **configs):
        self.dir = Path(run.out_dir) / run.name
        if (self.dir / "metrics.jsonl").exists():
            raise FileExistsError(f"{self.dir} already holds a run; pick another name")
        self.dir.mkdir(parents=True, exist_ok=True)
        record = {"run": to_dict(run), **{k: to_dict(v) for k, v in configs.items()},
                  "env": environment()}
        (self.dir / "config.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
        self._file = open(self.dir / "metrics.jsonl", "w", encoding="utf-8", newline="\n")
        self._t0 = time.time()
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
