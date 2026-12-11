"""CPU smoke runs: both models on a tiny version of each synthetic task, logged through RunLogger.

These show that the pipeline (data -> model -> loss -> optimiser -> eval -> log) runs end to end. In the recorded run most
model/task pairs ended above chance, but the transformer on induction heads stayed at chance (0.156 vs about 0.143) after
400 steps; that may be under-training and has not been investigated. They are NOT results: tiny sizes, one seed.

    .venv\\Scripts\\python.exe scripts\\smoke_cpu.py --out runs\\smoke
"""
import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mamba import MambaConfig, MambaLM, RunConfig
from mamba.baseline import TransformerLM, match_to_mamba
from mamba.config import TrainConfig
from mamba.data import (InductionTask, MQARTask, SelectiveCopyTask, induction_batch, mqar_batch, selective_copy_batch)
from mamba.train import train

TASKS = {
    "selective_copy": (SelectiveCopyTask(seq_len=24, vocab=8, n_memorize=3), selective_copy_batch),
    "induction": (InductionTask(seq_len=32, vocab=8), induction_batch),
    "mqar": (MQARTask(seq_len=32, n_pairs=3, n_queries=3, n_keys=8, n_values=8), mqar_batch),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/smoke")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    a = ap.parse_args()
    summary = {}
    for name in a.tasks:
        task, make = TASKS[name]
        vocab = task.vocab
        mcfg = MambaConfig(d_model=32, n_layer=2, vocab_size=vocab, d_state=8, scan="fast")
        tcfg = match_to_mamba(mcfg, 32, 2, 2, tol=0.1)
        for label, build in (("mamba", lambda: MambaLM(mcfg)), ("transformer", lambda: TransformerLM(tcfg))):
            torch.manual_seed(0)
            model = build()
            cfg = TrainConfig(steps=a.steps, batch_size=32, lr=3e-3, warmup_steps=20, log_every=20, eval_every=100,
                              eval_batches=8, ckpt_every=a.steps, seed=0)
            t0 = time.time()
            out = train(model, lambda split, i: make(task, cfg.batch_size, 0, split, i), cfg,
                        RunConfig(name=f"{name}_{label}", out_dir=a.out), model_cfg=mcfg if label == "mamba" else tcfg)
            summary[f"{name}/{label}"] = {**out, "params": model.num_params(), "seconds": round(time.time() - t0, 1)}
            print(name, label, summary[f"{name}/{label}"], flush=True)
    pathlib.Path(a.out, "smoke_summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
