"""Learnability check (EXPERIMENTS.md, before E1-E5): one seed per task, 10% of the planned steps, Mamba (kernel scan) and the
matched transformer, fp16 AMP on one GPU. It asks only whether the loss and accuracy move away from chance at all; it is
NOT an experiment result and nothing from it is reported as one. E5 (language model) is not included: its data path was never run.

    .venv\\Scripts\\python.exe scripts\\learnability_check.py --out runs\\learnability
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
from mamba.data import InductionTask, MQARTask, SelectiveCopyTask, induction_batch, mqar_batch, selective_copy_batch

# name: (experiment, task, batch function, batch size, steps = 10% of the planned count, weight decay)
CHECKS = {
    "E1_induction_L256": ("E1", InductionTask(seq_len=256, vocab=16), induction_batch, 8, 5000, 0.0),
    "E2a_selcopy_L512": ("E2a", SelectiveCopyTask(seq_len=512, vocab=16, n_memorize=16), selective_copy_batch, 64, 2000, 0.1),
    "E2b_selcopy_L4096": ("E2b", SelectiveCopyTask(seq_len=4096, vocab=16, n_memorize=16), selective_copy_batch, 16, 2000, 0.1),
    "E4_mqar_L256_p16": ("E4", MQARTask(seq_len=256, n_pairs=16, n_queries=8, n_keys=32, n_values=32), mqar_batch, 64, 3000, 0.1),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/learnability")
    ap.add_argument("--checks", nargs="+", default=list(CHECKS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scan", default="kernel")
    ap.add_argument("--steps", type=int, default=None, help="override the step count (pipeline test only)")
    a = ap.parse_args()
    summary = {}
    for name in a.checks:
        exp, task, make, bs, steps, wd = CHECKS[name]
        steps = a.steps or steps
        mcfg = MambaConfig(d_model=64, n_layer=2, vocab_size=task.vocab, scan=a.scan)
        tcfg = match_to_mamba(mcfg, 64, 2, 2, tol=0.03)
        for label in ("mamba", "transformer"):
            torch.manual_seed(0)
            model = MambaLM(mcfg) if label == "mamba" else TransformerLM(tcfg)
            cfg = TrainConfig(steps=steps, batch_size=bs, lr=1e-3, weight_decay=wd, warmup_steps=min(100, steps // 10), log_every=min(100, steps),
                              eval_every=min(500, steps), eval_batches=16, ckpt_every=steps, seed=0, amp=True)
            t0 = time.time()
            out = train_run(model, make, task, cfg, f"{name}_{label}", a.out, mcfg if label == "mamba" else tcfg, a.device)
            summary[f"{name}/{label}"] = {**out, "experiment": exp, "steps": steps, "batch": bs, "params": model.num_params(),
                                          "seconds": round(time.time() - t0, 1)}
            print(name, label, summary[f"{name}/{label}"], flush=True)
            pathlib.Path(a.out).mkdir(parents=True, exist_ok=True)
            pathlib.Path(a.out, "learnability_summary.json").write_text(json.dumps(summary, indent=1))


def train_run(model, make, task, cfg, run_name, out_dir, model_cfg, device):
    from mamba.train import train
    return train(model, lambda split, i: make(task, cfg.batch_size, 0, split, i), cfg, RunConfig(name=run_name, out_dir=out_dir),
                 model_cfg=model_cfg, device=device)


if __name__ == "__main__":
    main()
