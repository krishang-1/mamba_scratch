"""E5 data path end to end: TinyStories slice -> BPE tokenizer (trained on the train stories only) -> token streams -> a few training
steps of Mamba and the matched transformer (d=256, 4 layers, vocab 4096, as in EXPERIMENTS.md E5). Pipeline check, not a result.
Needs `tokenizers`, `datasets` and network access (the first call downloads TinyStories shards into the Hugging Face cache).

    .venv\\Scripts\\python.exe scripts\\lm_pipeline.py --out runs\\lm_pipeline --train-stories 3000 --val-stories 300 --steps 20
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
from mamba.data import encode_stream, lm_batch, tinystories_texts, train_bpe
from mamba.train import train


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/lm_pipeline")
    ap.add_argument("--train-stories", type=int, default=3000)
    ap.add_argument("--val-stories", type=int, default=300)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--scan", default="fast")
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    train_texts = list(tinystories_texts("train", a.train_stories))
    val_texts = list(tinystories_texts("validation", a.val_stories))
    t_load = time.time() - t0
    tok = train_bpe(train_texts, a.vocab)
    tok.save(str(out / "tokenizer.json"))
    train_ids, val_ids = encode_stream(tok, train_texts), encode_stream(tok, val_texts)
    t_tok = time.time() - t0 - t_load
    info = {"train_stories": len(train_texts), "val_stories": len(val_texts), "train_tokens": int(len(train_ids)), "val_tokens": int(len(val_ids)),
            "tokens_per_story": round(len(train_ids) / len(train_texts), 1), "vocab": tok.get_vocab_size(), "max_id": int(max(train_ids.max(), val_ids.max())),
            "bytes_per_token": round(sum(len(t.encode()) for t in train_texts) / len(train_ids), 2), "load_s": round(t_load, 1), "tokenize_s": round(t_tok, 1),
            "ln_vocab": round(float(np.log(tok.get_vocab_size())), 3)}
    print(json.dumps(info), flush=True)
    mcfg = MambaConfig(d_model=256, n_layer=4, vocab_size=tok.get_vocab_size(), scan=a.scan)
    tcfg = match_to_mamba(mcfg, 256, 4, 4, tol=0.03)
    results = {"data": info}
    for label in ("mamba", "transformer"):
        torch.manual_seed(0)
        model = MambaLM(mcfg) if label == "mamba" else TransformerLM(tcfg)
        cfg = TrainConfig(steps=a.steps, batch_size=a.batch, lr=1e-3, warmup_steps=min(10, a.steps), log_every=5, eval_every=a.steps, eval_batches=4,
                          ckpt_every=a.steps, amp=a.device.startswith("cuda"))
        t1 = time.time()
        res = train(model, lambda split, i: lm_batch(train_ids, val_ids, a.seq_len, a.batch, 0, split, i), cfg, RunConfig(name=label, out_dir=str(out)),
                    model_cfg=mcfg if label == "mamba" else tcfg, device=a.device)
        results[label] = {**res, "params": model.num_params(), "seconds": round(time.time() - t1, 1)}
        print(label, results[label], flush=True)
    (out / "lm_pipeline_summary.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
