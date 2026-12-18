"""E4 diagnosis on the CPU (tiny sizes): does a 2-layer transformer learn our MQAR-style format and the Zoology format?

    .venv\\Scripts\\python.exe scripts\\mqar_format_check.py OUT.json [--steps 3000] [--seeds 0 1]

Both formats at L=64, 4 pairs, 16 keys, 16 values (ours: 2 queries per sequence; Zoology: every pair queried, the value following each query key).
Transformer d=64, 2 layers, 2 heads, d_ff matched to Mamba d=64 as in E4 (match_to_mamba), AdamW lr 1e-3, weight decay 0.1, warmup 100, cosine to 10%, batch 64,
fp32 on the CPU. "Learned" (fixed before the runs): token accuracy over the query positions >= 0.9 on 1,024 held-out sequences. Tiny and short: says nothing
about L=256 or about Mamba; only whether the format itself is learnable by this transformer at this size.
"""
import argparse
import json
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mamba import MambaConfig, RunConfig
from mamba.baseline import TransformerLM, match_to_mamba
from mamba.config import TrainConfig
from mamba.data import MQARTask, ZoologyMQARTask, mqar_batch, zoology_mqar_batch
from mamba.train import train

FORMATS = {"ours": (MQARTask(seq_len=64, n_pairs=4, n_queries=2, n_keys=16, n_values=16), mqar_batch),
           "zoology": (ZoologyMQARTask(seq_len=64, n_pairs=4, n_keys=16, n_values=16), zoology_mqar_batch)}
LEARNED = 0.9


def run(fmt, seed, steps, out):
    task, make = FORMATS[fmt]
    tcfg = match_to_mamba(MambaConfig(d_model=64, n_layer=2, vocab_size=task.vocab, scan="fast"), 64, 2, 2, tol=0.03)
    torch.manual_seed(seed)
    model = TransformerLM(tcfg)
    cfg = TrainConfig(steps=steps, batch_size=64, lr=1e-3, weight_decay=0.1, warmup_steps=100, log_every=100, eval_every=steps, eval_batches=16,
                      ckpt_every=10 ** 9, seed=seed, amp=False)
    t0 = time.time()
    final = train(model, lambda split, i: make(task, 64, seed, split, i), cfg, RunConfig(name=f"{fmt}_s{seed}", seed=seed, out_dir=out),
                  model_cfg=tcfg, resume=False, device="cpu")
    return {"format": fmt, "seed": seed, "steps": steps, "token_acc": final["token_acc"], "seq_acc": final["seq_acc"], "loss": final["loss"],
            "learned": final["token_acc"] >= LEARNED, "seconds": round(time.time() - t0, 1), "params": model.num_params()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    work = pathlib.Path(a.out).with_suffix("")
    res = {"settings": __doc__.split("\n\n")[2].strip(), "runs": []}
    for fmt in FORMATS:
        for s in a.seeds:
            r = run(fmt, s, a.steps, str(work))
            res["runs"].append(r)
            print(r, flush=True)
    res["learned_by_format"] = {f: [r["learned"] for r in res["runs"] if r["format"] == f] for f in FORMATS}
    pathlib.Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
