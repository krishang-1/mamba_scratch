"""Amendment 20: factorial ablation of the three differences between our MQAR-style format and the Zoology format (CPU, tiny scale, transformer only).

    .venv\\Scripts\\python.exe scripts\\mqar_ablation.py OUT_DIR [--seeds 0 1] [--steps 3000] [--jobs 2] [--threads 4]

8 cells (MQARVariantTask: all_queried x echo_value x power_law) x seeds, each trained exactly as scripts/mqar_format_check.py trains (L=256, 4 pairs,
16 keys, 16 values, transformer d=64, 2 layers, 2 heads, d_ff matched to Mamba d=64, AdamW lr 1e-3, weight decay 0.1, warmup 100, cosine to 10%,
batch 64, fp32 CPU, 3,000 steps, final evaluation on 1,024 held-out sequences). Writes OUT_DIR/<cell>_s<seed>.json per run; a finished run is not
repeated, so the script can be restarted. --jobs runs in parallel, each with --threads torch threads (the format check ran one run with torch's default, 4).
"""
import argparse
import concurrent.futures
import itertools
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

CELLS = list(itertools.product([False, True], repeat=3))        # (all_queried, echo_value, power_law); (F, F, F) is ours, (T, T, T) is Zoology


def cell_name(c):
    q, e, p = c
    return f"q{'all' if q else 'half'}_echo{int(e)}_{'pow' if p else 'uni'}"


def one(c, seed, steps, out, threads):
    import torch
    from mamba import MambaConfig, RunConfig
    from mamba.baseline import TransformerLM, match_to_mamba
    from mamba.config import TrainConfig
    from mamba.data import MQARVariantTask, mqar_variant_batch
    from mamba.train import train
    torch.set_num_threads(threads)
    task = MQARVariantTask(seq_len=256, n_pairs=4, n_keys=16, n_values=16, all_queried=c[0], echo_value=c[1], power_law=c[2])
    tcfg = match_to_mamba(MambaConfig(d_model=64, n_layer=2, vocab_size=task.vocab, scan="fast"), 64, 2, 2, tol=0.03)
    torch.manual_seed(seed)
    model = TransformerLM(tcfg)
    cfg = TrainConfig(steps=steps, batch_size=64, lr=1e-3, weight_decay=0.1, warmup_steps=100, log_every=100, eval_every=steps, eval_batches=16,
                      ckpt_every=10 ** 9, seed=seed, amp=False)
    name = f"{cell_name(c)}_s{seed}"
    t0 = time.time()
    final = train(model, lambda split, i: mqar_variant_batch(task, 64, seed, split, i), cfg, RunConfig(name=name, seed=seed, out_dir=str(out / "runs")),
                  model_cfg=tcfg, resume=False, device="cpu")
    rec = {"cell": cell_name(c), "all_queried": c[0], "echo_value": c[1], "power_law": c[2], "seed": seed, "steps": steps, "token_acc": final["token_acc"],
           "seq_acc": final["seq_acc"], "loss": final["loss"], "seconds": round(time.time() - t0, 1), "params": model.num_params(), "threads": threads}
    (out / f"{name}.json").write_text(json.dumps(rec, indent=1))
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    todo = [(c, s) for s in a.seeds for c in CELLS if not (out / f"{cell_name(c)}_s{s}.json").exists()]
    with concurrent.futures.ProcessPoolExecutor(a.jobs) as ex:
        for rec in ex.map(one, *zip(*todo), [a.steps] * len(todo), [out] * len(todo), [a.threads] * len(todo)) if todo else []:
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
