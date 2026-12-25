"""One Amendment 23 run: e4z at 16 pairs (Zoology format, Amendment 17a), lr 3e-3, up to 90,000 steps, with the early stop of Amendment 23.

    python scripts/a23_run.py --model mamba|transformer --seed S --out DIR [--deadline EPOCH_S] [--steps N] [--device cpu --scan fast]

The model, data, optimiser and schedule are exactly `run_experiment.py e4z --pairs 16 --lr 3e-3 --steps 90000` (Amendment 22a); only the
evaluation and stopping differ (Amendment 23):
- every 2,500 steps: the check eval on a fixed set of 256 held-out sequences (the first 4 eval batches, a subset of the scored set), a
  checkpoint, and per-position token accuracy on the same 256 sequences (positions.jsonl; diagnostics only; written after the
  checkpoint, so a session cut between the two leaves that chunk's line missing);
- early stop: the run stops once the check eval's sequence accuracy is >= 0.99 at two consecutive check evals (`early_stop`);
- at the end (early stop, 90,000 steps, or a stop by train()): the scored eval on the full 1,024-sequence eval set, as in A22 (summary.json).
Training runs in 2,500-step chunks of `train()`, which resumes from the chunk's checkpoint; the batches depend only on the seed and the step,
so a cut and resumed run is the same computation. --deadline: before each chunk, exit with code 3 (no summary; resumable) if the chunk could
not finish by then (1.5 x the last chunk's time, 300 s before the first).
"""
import argparse
import json
import pathlib
import sys
import time

import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from mamba.baseline import TransformerLM, match_to_mamba
from mamba.config import MambaConfig, RunConfig, TrainConfig
from mamba.data import IGNORE, ZoologyMQARTask, zoology_mqar_batch
from mamba.eval import evaluate
from mamba.model import MambaLM
from mamba.train import train
import run_experiment as rx

LR, PAIRS, STEPS, CHUNK = 3e-3, 16, 90_000, 2500
BATCH = rx.BATCH                                    # 64
CHECK_BATCHES, SCORED_BATCHES = 4, rx.EVAL_SEQ // rx.BATCH   # 256 and 1,024 sequences
STOP_AT, STOP_TIMES = 0.99, 2
CUT = 3                                             # exit code: stopped before the deadline, resumable


def name(model, seed):
    return f"e4z_{model}_p{PAIRS}_lr{LR:g}_s{seed}"


def early_stop(check_accs):
    """Amendment 23: True once the last STOP_TIMES check evals (consecutive) all have sequence accuracy >= STOP_AT."""
    return len(check_accs) >= STOP_TIMES and all(a >= STOP_AT for a in check_accs[-STOP_TIMES:])


def ckpt_step(run_dir):
    p = pathlib.Path(run_dir) / "ckpt.pt"
    return torch.load(p, map_location="cpu", weights_only=False)["step"] if p.exists() else 0


def check_accs(run_dir, upto):
    """Sequence accuracies of the check evals logged up to step `upto` (the checkpoint's), in step order. An eval logged after the
    checkpoint (a session cut between the two) is redone on resume, so it is not counted."""
    p = pathlib.Path(run_dir) / "metrics.jsonl"
    if not p.exists():
        return []
    return [e["eval_seq_acc"] for e in map(json.loads, p.open()) if "eval_seq_acc" in e and e["step"] <= upto]


@torch.no_grad()
def positions(model, batch_at, n_batches, device, amp):
    """Token accuracy at each sequence position over the check set: {position: [right, n]} for positions with a target."""
    model.eval()
    right = n = None
    for i in range(n_batches):
        x, y = (t.to(device) for t in batch_at(i))
        with torch.autocast(device.split(":")[0], dtype=torch.float16, enabled=amp and device.startswith("cuda")):
            pred = model(x).argmax(-1)
        mask = y != IGNORE
        r, c = ((pred == y) & mask).sum(0), mask.sum(0)
        right, n = (r, c) if right is None else (right + r, n + c)
    return {int(j): [int(right[j]), int(n[j])] for j in torch.nonzero(n).flatten()}


def main(model_name, seed, out, deadline=None, steps=STEPS, device="cuda", scan="kernel", chunk=CHUNK):
    task = ZoologyMQARTask(seq_len=256, n_pairs=PAIRS, n_keys=32, n_values=32)
    mcfg = MambaConfig(d_model=64, n_layer=2, vocab_size=task.vocab, scan=scan)
    tcfg = match_to_mamba(mcfg, 64, 2, 2, tol=0.03) if model_name == "transformer" else None
    run = RunConfig(name=name(model_name, seed), seed=seed, out_dir=str(out))
    d = pathlib.Path(out) / run.name
    if (d / "summary.json").exists():
        print("already done:", run.name, flush=True)
        return 0
    torch.manual_seed(seed)
    model = MambaLM(mcfg) if model_name == "mamba" else TransformerLM(tcfg)
    amp = device.startswith("cuda")
    cfg = TrainConfig(steps=steps, batch_size=BATCH, lr=LR, weight_decay=0.1, warmup_steps=100, log_every=100, eval_every=chunk,
                      eval_batches=CHECK_BATCHES, ckpt_every=chunk, seed=seed, amp=amp)
    make = lambda split, i: zoology_mqar_batch(task, BATCH, seed, split, i)
    t0, last, early, result = time.time(), 300.0, None, {}
    while True:
        done = ckpt_step(d)                                          # a checkpoint and a check eval end every chunk
        accs = check_accs(d, done)
        if early_stop(accs):
            early = done
            break
        if done >= steps or result.get("stopped_loss_scale_below_1_at_step") is not None:
            break
        if deadline is not None and time.time() + 1.5 * last > deadline:
            print("cut before the deadline at step", done, flush=True)
            return CUT
        c0 = time.time()
        result = train(model, make, cfg, run, model_cfg=mcfg if model_name == "mamba" else tcfg, resume=True, stop_at=min(done + chunk, steps), device=device)
        last = time.time() - c0
        if result.get("stopped_loss_scale_below_1_at_step") is None:
            with open(d / "positions.jsonl", "a") as f:
                f.write(json.dumps({"step": min(done + chunk, steps), "right_n": positions(model, lambda i: make("eval", i), CHECK_BATCHES, device, amp)}) + "\n")
    scored = evaluate(model, lambda i: make("eval", i), SCORED_BATCHES, device, amp)
    done = ckpt_step(d)
    accs = check_accs(d, done)
    summary = {**scored, "run": run.name, "exp": "a23", "model": model_name, "seed": seed, "pairs": PAIRS, "lr": LR, "batch": BATCH, "steps": steps,
               "steps_done": done, "early_stopped_at": early, "check_seq_acc": accs,
               "stopped_loss_scale_below_1_at_step": result.get("stopped_loss_scale_below_1_at_step"),
               "eval_sequences": SCORED_BATCHES * BATCH, "check_sequences": CHECK_BATCHES * BATCH, "params": model.num_params(),
               "seconds_this_process": round(time.time() - t0, 1)}
    (d / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: summary[k] for k in ("run", "seq_acc", "steps_done", "early_stopped_at")}), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mamba", "transformer"], required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--deadline", type=float, default=None)
    ap.add_argument("--steps", type=int, default=STEPS, help="tests only")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scan", default="kernel")
    ap.add_argument("--chunk", type=int, default=CHUNK, help="tests only")
    a = ap.parse_args()
    sys.exit(main(a.model, a.seed, a.out, a.deadline, a.steps, a.device, a.scan, a.chunk))
