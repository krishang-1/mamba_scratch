"""E5 run: language-model parity at small scale (EXPERIMENTS.md E5). Reads the prepared TinyStories streams (scripts/prepare_tinystories.py) from disk,
no network. NOT RUN ON A GPU YET: the learning rate and warmup are not fixed in EXPERIMENTS.md and need an amendment first (--lr is required, no default).

    .venv\\Scripts\\python.exe scripts\\run_e5.py --data data\\tinystories_bpe4096 --model mamba --lr 1e-3 --seed 0 --out runs\\e5 --device cuda

Mamba d=256, 4 layers, vocab 4096 (scan=kernel); transformer d=256, 4 layers, 4 heads, d_ff matched within 3%; L=512, batch 32, 6,100 steps (= 100M tokens), weight decay 0.1,
betas (0.9, 0.95), cosine to 10% after --warmup steps, clip 1.0, fp16 AMP. Validation loss = mean cross-entropy (nats per token) over --eval-batches random windows of the
validation stream, the same windows for both models of a seed (data seed = run seed).
"""
import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mamba import MambaConfig, MambaLM, RunConfig
from mamba.baseline import TransformerLM, match_to_mamba
from mamba.config import TrainConfig
from mamba.data import lm_batch
from mamba.train import train


def load_streams(data_dir):
    d = pathlib.Path(data_dir)
    counts = json.loads((d / "counts.json").read_text())
    train_ids = np.memmap(d / "train.u16.bin", dtype=np.uint16, mode="r")
    val_ids = np.memmap(d / "val.u16.bin", dtype=np.uint16, mode="r")
    assert len(train_ids) == counts["train_tokens"] and len(val_ids) == counts["val_tokens"], "stream lengths do not match counts.json"
    return train_ids, val_ids, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", choices=["mamba", "transformer"], required=True)
    ap.add_argument("--lr", type=float, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="runs/e5")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scan", default="kernel")
    ap.add_argument("--steps", type=int, default=6100)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--eval-batches", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--headroom-every", type=int, default=500)
    a = ap.parse_args()
    train_ids, val_ids, counts = load_streams(a.data)
    vocab = counts["vocab"]
    mcfg = MambaConfig(d_model=256, n_layer=4, vocab_size=vocab, scan=a.scan)
    tcfg = match_to_mamba(mcfg, 256, 4, 4, tol=0.03)
    torch.manual_seed(a.seed)
    model = MambaLM(mcfg) if a.model == "mamba" else TransformerLM(tcfg)
    cfg = TrainConfig(steps=a.steps, batch_size=a.batch, lr=a.lr, weight_decay=0.1, warmup_steps=a.warmup, log_every=50, eval_every=min(a.eval_every, a.steps),
                      eval_batches=a.eval_batches, ckpt_every=1000, seed=a.seed, amp=a.device.startswith("cuda"), headroom_every=a.headroom_every)
    name = f"e5_{a.model}_lr{a.lr:g}_s{a.seed}"
    t0 = time.time()
    final = train(model, lambda split, i: lm_batch(train_ids, val_ids, a.seq_len, a.batch, a.seed, split, i), cfg, RunConfig(name=name, seed=a.seed, out_dir=a.out),
                  model_cfg=mcfg if a.model == "mamba" else tcfg, resume=True, device=a.device)
    summary = {**final, "run": name, "model": a.model, "lr": a.lr, "seed": a.seed, "steps": a.steps, "batch": a.batch, "seq_len": a.seq_len, "params": model.num_params(),
               "train_tokens_seen": a.steps * a.batch * a.seq_len, "val_tokens_scored": a.eval_batches * a.batch * a.seq_len, "script_seconds": round(time.time() - t0, 1)}
    (pathlib.Path(a.out) / name / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
