"""One run of E1 or E2a exactly as fixed in EXPERIMENTS.md (Amendments 1-3). Writes summary.json (and lengths.json for E1) next to metrics.jsonl.

    .venv\\Scripts\\python.exe scripts\\run_experiment.py e1 --model mamba --lr 2e-4 --seed 0 --out runs\\e1 --device cuda

e1:  induction heads L=256 vocab 16, batch 64, 50,000 steps, AdamW wd 0, then accuracy at L = 256 ... 16384 on >= 1,000 sequences per length.
e2a: selective copying L=512 vocab 16 with 16 tokens, batch 64, 40,000 steps, lr 1e-3, wd 0.1.
e3ih: induction heads at L=256 (Amendment 7 option A); with --len-eval also the length evaluation of e1 (Amendment 14).
e4:  MQAR-style task (Amendment 6): L=256, 32 keys, 32 values, --pairs in {4, 8, 16, 32}, queries = pairs / 2, batch 64, 30,000 steps, lr 1e-3, wd 0.1;
     no length evaluation (the run summary is the final evaluation on 1,024 sequences).
e4z: E4 in the Zoology query format (Amendment 17): as e4, but ZoologyMQARTask (every pair queried, the value follows each query key), --pairs in {4, 16};
     --pairs 64 (Amendment 22) uses 64 keys and 64 values.
Common: betas (0.9, 0.95), warmup 100 then cosine to 10%, clip 1.0, fp16 AMP; Mamba d=64 2 layers scan=kernel; transformer d=64, 2 layers, 2 heads, d_ff matched within 3%.
The model init seed and the data seed are both --seed, so both models of one seed see the same training and evaluation sequences.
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
from mamba.data import (InductionTask, MQARTask, SelectiveCopyTask, ZoologyMQARTask, induction_batch, mqar_batch, selective_copy_batch,
                        zoology_mqar_batch)
from mamba.eval import eval_lengths
from mamba.train import train

LENGTHS = (256, 512, 1024, 2048, 4096, 8192, 16384)
EXPERIMENTS = {
    "e1": dict(task=InductionTask(seq_len=256, vocab=16), make=induction_batch, steps=50_000, wd=0.0, eval_every=2500, lr=None),
    "e4": dict(task=None, make=mqar_batch, steps=30_000, wd=0.1, eval_every=2500, lr=1e-3),
    "e4z": dict(task=None, make=zoology_mqar_batch, steps=30_000, wd=0.1, eval_every=2500, lr=1e-3),        # Amendment 17: everything else as e4 (Amendment 6a)
    "e2a": dict(task=SelectiveCopyTask(seq_len=512, vocab=16, n_memorize=16), make=selective_copy_batch, steps=40_000, wd=0.1, eval_every=2000, lr=1e-3),
    # E3 on induction heads (Amendment 7, option A): train L=256 as E1, 25,000 steps, lr 1e-3, no length sweep (final accuracy at L=256 only)
    "e3ih": dict(task=InductionTask(seq_len=256, vocab=16), make=induction_batch, steps=25_000, wd=0.0, eval_every=2500, lr=1e-3),
}
# E3 variants of the Mamba config (Amendment 7); "default" is the unmodified model. Mamba only.
VARIANTS = {
    "default": {},
    "allfixed": dict(selective_delta=False, selective_B=False, selective_C=False),
    "nodelta": dict(selective_delta=False),
    "noB": dict(selective_B=False),
    "noC": dict(selective_C=False),
    "noconv": dict(use_conv=False),
    "n1": dict(d_state=1),
    "n4": dict(d_state=4),
    "narrow": dict(dt_min=0.01, dt_max=0.02),
    "zoh": dict(b_disc="zoh"),
}
BATCH, EVAL_SEQ = 64, 1024


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp", choices=list(EXPERIMENTS))
    ap.add_argument("--model", choices=["mamba", "transformer"], required=True)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", default="runs/experiments")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scan", default="kernel")
    ap.add_argument("--variant", choices=list(VARIANTS), default="default", help="E3 variant of the Mamba config (Amendment 7); Mamba only")
    ap.add_argument("--pairs", type=int, default=None, help="e4 and e4z only: number of key-value pairs")
    ap.add_argument("--steps", type=int, default=None, help="override: pipeline tests, and the shorter E4 pilot of Amendment 13")
    ap.add_argument("--lengths", type=int, nargs="+", default=list(LENGTHS), help="evaluation lengths (e1, and e3ih with --len-eval)")
    ap.add_argument("--len-eval", action="store_true", help="e3ih only: after training, evaluate at --lengths exactly as e1 does (Amendment 14)")
    a = ap.parse_args()
    e = EXPERIMENTS[a.exp]
    lr, steps, task, make = a.lr or e["lr"], a.steps or e["steps"], e["task"], e["make"]
    if lr is None:
        sys.exit("e1 needs --lr")
    if a.exp == "e4":
        if a.pairs not in (4, 8, 16, 32):
            sys.exit("e4 needs --pairs in 4 8 16 32")
        task = MQARTask(seq_len=256, n_pairs=a.pairs, n_queries=a.pairs // 2, n_keys=32, n_values=32)
    if a.exp == "e4z":
        if a.pairs not in (4, 16, 64):
            sys.exit("e4z needs --pairs in 4 16 (Amendment 17) or 64 (Amendment 22)")
        nk = 64 if a.pairs == 64 else 32                     # 64 pairs need 64 distinct keys (Amendment 22a); L=256 is then exactly 4 x 64
        task = ZoologyMQARTask(seq_len=256, n_pairs=a.pairs, n_keys=nk, n_values=nk)          # vocabulary 65 as e4; 129 at 64 pairs
    if a.variant != "default" and a.model != "mamba":
        sys.exit("--variant applies to the Mamba model only")
    if a.exp == "e3ih" and a.model != "mamba":
        sys.exit("e3ih is a Mamba-only experiment")
    if a.len_eval and a.exp != "e3ih":
        sys.exit("--len-eval applies to e3ih only (e1 always evaluates by length)")
    tag = f"_{a.variant}" if (a.variant != "default" or a.exp == "e3ih") else ""     # the E1/E2a/E4 run names are unchanged
    name = f"{a.exp}_{a.model}_p{a.pairs}_lr{lr:g}_s{a.seed}" if a.exp in ("e4", "e4z") else f"{a.exp}_{a.model}{tag}_lr{lr:g}_s{a.seed}"
    run_dir = pathlib.Path(a.out) / name
    if (run_dir / "summary.json").exists():
        print("already done:", name, flush=True)
        return
    mcfg = MambaConfig(d_model=64, n_layer=2, vocab_size=task.vocab, scan=a.scan, **VARIANTS[a.variant])
    tcfg = match_to_mamba(mcfg, 64, 2, 2, tol=0.03) if a.model == "transformer" else None      # the matching counts the default architecture only
    torch.manual_seed(a.seed)
    model = MambaLM(mcfg) if a.model == "mamba" else TransformerLM(tcfg)
    cfg = TrainConfig(steps=steps, batch_size=BATCH, lr=lr, weight_decay=e["wd"], warmup_steps=100, log_every=100, eval_every=min(e["eval_every"], steps),
                      eval_batches=EVAL_SEQ // BATCH, ckpt_every=5000, seed=a.seed, amp=a.device.startswith("cuda"))
    t0 = time.time()
    final = train(model, lambda split, i: make(task, BATCH, a.seed, split, i), cfg, RunConfig(name=name, seed=a.seed, out_dir=a.out),
                  model_cfg=mcfg if a.model == "mamba" else tcfg, resume=True, device=a.device)
    t_train = time.time() - t0
    summary = {**final, "run": name, "exp": a.exp, "model": a.model, "variant": a.variant, "lr": lr, "seed": a.seed, "pairs": a.pairs, "batch": BATCH, "steps": steps, "params": model.num_params(),
               "eval_sequences": cfg.eval_batches * BATCH, "train_seconds": round(t_train, 1)}
    if a.exp == "e1" or a.len_eval:
        t1 = time.time()
        res = eval_lengths(model, lambda L: (lambda bs, i, T=InductionTask(seq_len=L, vocab=16): induction_batch(T, bs, a.seed, "eval", i)),
                           a.lengths, n_min=1000, device=a.device, amp=cfg.amp)
        (run_dir / "lengths.json").write_text(json.dumps({str(k): v for k, v in res.items()}, indent=1))
        summary["length_eval_seconds"] = round(time.time() - t1, 1)
        summary["acc_by_length"] = {str(k): v["seq_acc"] for k, v in res.items()}
    summary["script_seconds"] = round(time.time() - t0, 1)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
