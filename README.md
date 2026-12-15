# mamba_scratch

Mamba ([Gu & Dao, 2023](https://arxiv.org/abs/2312.00752)) written from scratch in PyTorch: the
selective state space layer, the Mamba block and a small language model, each checked against a slow
reference. A Triton GPU scan kernel (validated on one Kaggle T4) and the code for a controlled comparison with a same-size
transformer exist. A first batch of comparison runs (E1 induction heads, E2a selective copying; REPORT.md section 7) has been made, and **6 of its 9 Mamba runs
failed numerically under fp16** (NaN weights or a collapsed loss scale), so they do not test the claims they were meant to test. The cause was traced
to an fp16 overflow in the Mamba mixer and fixed (REPORT.md section 8, bug B14). A repeat of the 9 Mamba runs with the fix is defined in
`EXPERIMENTS.md` (Amendment 4); its results are not reported here. The MQAR-style task here is not a Zoology reproduction (REPORT.md section 6).

The model code does not use `mamba_ssm`, `causal-conv1d` or Hugging Face model classes.

## Status

| Phase | Content | State |
|---|---|---|
| 0 | Configs, seeding, run logging, test set-up | done |
| 1 | Reference selective scan, Mamba block, recurrent `step()` | done |
| 2 | Fast scan in PyTorch (`mamba/ssm_scan.py`), tested against the reference on CPU | done |
| 3 | GPU kernel (Triton): forward and backward. Written; correctness and a benchmark on one Kaggle T4 (see REPORT.md / PROJECT_LOG.md for the exact runs) | done on one T4, not elsewhere |
| 4 | Experiment code: transformer baseline, synthetic tasks, training loop, ablation switches, statistics, benchmarks. CPU-tested | done |
| 4b | E1 and E2a, 18 runs on Kaggle T4s (REPORT.md section 7) | run once; 6 of 9 Mamba runs failed numerically (fp16), no transformer run did; the literal criterion outputs are not tests of the claims |
| 4c | Bug B14 (fp16 overflow of the gated product in the Mamba mixer): diagnosis, fix, tests, speed cost (12% to 18% slower Mamba training steps) | fix done and tested; not yet shown to prevent the failures in a full run |
| 5 | Mamba-2 / SSD: three reference forms on CPU, tested equal. No speed claims | done (reference only) |

The only training results so far are the E1 and E2a runs of Job I. Because most of the Mamba runs failed numerically, they say nothing reliable about Mamba
against the transformer. Benchmarks and smoke runs are in REPORT.md sections 2, 3 and 5.

## Layout

```
mamba/
  config.py     model and run configs
  ssm_ref.py    reference scan: discretisation and recurrence, one time step at a time
  ssm_scan.py   fast chunked scan with hand-written backward (backend "fast")
  ssm_lanes.py  per-lane CPU specification of the GPU kernel
  ssm_triton.py Triton kernel (backend "kernel"; needs a CUDA GPU)
  ssd_ref.py    Mamba-2 state-space duality, three reference forms
  baseline.py   transformer baseline (RMSNorm, RoPE, SwiGLU, KV cache)
  data.py       synthetic tasks, text and BPE data
  train.py eval.py   training loop (fp16 AMP, resumable) and evaluation
  ssm.py        SelectiveSSM: parameters, initialisation, choice of scan backend
  block.py      RMSNorm, Mamba block, residual wrapper, per-layer recurrent state
  model.py      MambaLM: full-sequence forward() and one-token step()
  utils.py      seeding, RunLogger (JSONL + CSV, optional W&B)
tests/          CPU tests run in about 30 s; tests marked `gpu` need CUDA and Triton and are skipped otherwise
scripts/        benchmarks, statistics, CPU smoke runs
results/        raw outputs of the Kaggle T4 runs that the numbers in REPORT.md come from
kaggle/         builds private Kaggle jobs (one code file with the package embedded)
REPORT.md       the maths, and later the experiments
PROJECT_LOG.md  decisions, results and open questions
```

## Run the tests

Windows, in `cmd.exe`:

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pytest
```

On Linux, activate with `source .venv/bin/activate` instead. `tests/test_external_reference.py`
compares the scan and the block with the official package, and is skipped when `mamba_ssm` is not installed.

## Use

```python
import torch
from mamba import MambaConfig, MambaLM

model = MambaLM(MambaConfig(d_model=64, n_layer=2, vocab_size=16))
ids = torch.randint(16, (1, 32))
logits = model(ids)                                   # (1, 32, 16)

states = model.init_state(batch=1)                    # fixed size, whatever the sequence length
for t in range(ids.shape[1]):
    step_logits, states = model.step(ids[:, t], states)   # equals logits[:, t]
```
