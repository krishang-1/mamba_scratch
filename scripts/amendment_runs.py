"""The runs fixed by EXPERIMENTS.md Amendment 2 (section c), one named run per call. Decisions are made from the saved summary only.

    .venv\\Scripts\\python.exe scripts\\amendment_runs.py e1_tf_lr2e-4 --out runs\\amend2 --device cuda

Runs: e1_tf_lr2e-4, e1_tf_lr1e-3 (transformer precondition, seed 0, batch 8, 50K steps);
      e1_tf_b64 (the batch-64 fallback, seed 1, 50K steps; pass --lr);  e2b_pilot (Mamba, L=4096 selective copying, 20K steps).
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
from mamba.data import InductionTask, SelectiveCopyTask, induction_batch, selective_copy_batch
from mamba.train import train

# name: (task, batch fn, model, batch, steps, lr, weight decay, seed, eval_every, eval sequences)
RUNS = {
    "e1_tf_lr2e-4": (InductionTask(seq_len=256, vocab=16), induction_batch, "transformer", 8, 50_000, 2e-4, 0.0, 0, 2500, 1000),
    "e1_tf_lr1e-3": (InductionTask(seq_len=256, vocab=16), induction_batch, "transformer", 8, 50_000, 1e-3, 0.0, 0, 2500, 1000),
    "e1_tf_b64": (InductionTask(seq_len=256, vocab=16), induction_batch, "transformer", 64, 50_000, None, 0.0, 1, 2500, 1000),
    "e2b_pilot": (SelectiveCopyTask(seq_len=4096, vocab=16, n_memorize=16), selective_copy_batch, "mamba", 16, 20_000, 1e-3, 0.1, 0, 2000, 256),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", choices=list(RUNS))
    ap.add_argument("--out", default="runs/amend2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lr", type=float, default=None, help="required for e1_tf_b64: the lr of the better precondition run")
    ap.add_argument("--steps", type=int, default=None, help="override, for pipeline tests only")
    ap.add_argument("--scan", default="kernel")
    a = ap.parse_args()
    task, make, which, bs, steps, lr, wd, seed, eval_every, n_eval = RUNS[a.run]
    lr = a.lr or lr
    if lr is None:
        sys.exit("this run needs --lr")
    steps = a.steps or steps
    mcfg = MambaConfig(d_model=64, n_layer=2, vocab_size=task.vocab, scan=a.scan)
    tcfg = match_to_mamba(mcfg, 64, 2, 2, tol=0.03)
    torch.manual_seed(seed)
    model = MambaLM(mcfg) if which == "mamba" else TransformerLM(tcfg)
    cfg = TrainConfig(steps=steps, batch_size=bs, lr=lr, weight_decay=wd, warmup_steps=100, log_every=100, eval_every=min(eval_every, steps),
                      eval_batches=-(-n_eval // bs), ckpt_every=5000, seed=seed, amp=a.device.startswith("cuda"))
    t0 = time.time()
    out = train(model, lambda split, i: make(task, bs, seed, split, i), cfg, RunConfig(name=a.run, seed=seed, out_dir=a.out),
                model_cfg=mcfg if which == "mamba" else tcfg, resume=True, device=a.device)
    summary = {**out, "run": a.run, "model": which, "params": model.num_params(), "lr": lr, "batch": bs, "steps": steps, "seed": seed,
               "eval_sequences": cfg.eval_batches * bs, "script_seconds": round(time.time() - t0, 1)}
    pathlib.Path(a.out, a.run, "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
