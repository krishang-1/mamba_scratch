"""Generation: latency per token and state memory against context length, Mamba step() vs transformer KV cache.

    .venv\\Scripts\\python.exe scripts\\bench_generate.py --device cuda --lengths 256 1024 4096 --out runs\\bench_generate

Each case first fills the context (cache of `length` tokens for the transformer; the Mamba state does not depend on it),
then times `reps` single-token steps. Memory is the exact byte size of the state tensors that the next token needs.
"""
import argparse
import json
import pathlib
import statistics
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from mamba import MambaConfig, MambaLM
from mamba.baseline import KVCache, TransformerLM, match_to_mamba


def nbytes_state(states) -> int:
    return sum(t.numel() * t.element_size() for s in states for t in (s if isinstance(s, tuple) else (s,)) if torch.is_tensor(t))


def time_steps(step, reps, sync):
    ts = []
    for _ in range(reps):
        sync()
        t0 = time.perf_counter()
        step()
        sync()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), min(ts), max(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--d-model", type=int, default=256)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=256)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--lengths", type=int, nargs="+", default=[256, 1024, 4096])
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default="runs/bench_generate")
    a = ap.parse_args()
    sync = torch.cuda.synchronize if a.device.startswith("cuda") else (lambda: None)
    mcfg = MambaConfig(d_model=a.d_model, n_layer=a.n_layer, vocab_size=a.vocab)
    tcfg = match_to_mamba(mcfg, a.d_model, a.n_layer, n_head=max(1, a.d_model // 64))
    mamba, tf = MambaLM(mcfg).to(a.device).eval(), TransformerLM(tcfg).to(a.device).eval()
    ids = torch.zeros(a.batch, dtype=torch.long, device=a.device)
    rows = []
    with torch.no_grad():
        mstate = mamba.init_state(a.batch)
        for length in a.lengths:
            cache = tf.init_cache(a.batch, length + a.reps + 1)
            cache = [KVCache(c.k, c.v, length) for c in cache]            # pretend `length` tokens are already cached
            st = {"m": mstate, "t": cache}

            def m_step():
                _, st["m"] = mamba.step(ids, st["m"])

            def t_step():
                _, new = tf.step(ids, st["t"])
                st["t"] = [KVCache(c.k, c.v, length) for c in new]        # keep the length fixed across repetitions

            for name, fn, key in (("mamba", m_step, "m"), ("transformer", t_step, "t")):
                fn()
                med, lo, hi = time_steps(fn, a.reps, sync)
                state_bytes = nbytes_state(st[key]) if key == "m" else sum(c.k[:, :, :length].numel() + c.v[:, :, :length].numel() for c in st[key]) * st[key][0].k.element_size()
                rows.append({"model": name, "context": length, "median_ms": 1e3 * med, "min_ms": 1e3 * lo, "max_ms": 1e3 * hi, "state_bytes": state_bytes})
                print(rows[-1], flush=True)
    meta = {"device": a.device, "gpu": torch.cuda.get_device_name(0) if a.device.startswith("cuda") else None, "torch": torch.__version__,
            "mamba_params": mamba.num_params(), "transformer_params": tf.num_params(), "batch": a.batch, "reps": a.reps, "dtype": "fp32"}
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench_generate.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1))
    lines = ["| model | context | ms/token median [min, max] | state bytes |", "|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['context']} | {r['median_ms']:.3f} [{r['min_ms']:.3f}, {r['max_ms']:.3f}] | {r['state_bytes']} |" for r in rows]
    (out / "bench_generate.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
