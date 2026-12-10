# mamba_scratch

Mamba ([Gu & Dao, 2023](https://arxiv.org/abs/2312.00752)) written from scratch in PyTorch: the
selective state space layer, the Mamba block and a small language model, each checked against a slow
reference. A custom GPU scan kernel and a controlled comparison with a same-size transformer come next.

The model code does not use `mamba_ssm`, `causal-conv1d` or Hugging Face model classes.

## Status

| Phase | Content | State |
|---|---|---|
| 0 | Configs, seeding, run logging, test set-up | done |
| 1 | Reference selective scan, Mamba block, recurrent `step()` | done |
| 2 | Fast scan in PyTorch (`mamba/ssm_scan.py`), tested against the reference on CPU | done |
| 3 | Custom GPU kernel, forward and backward, with benchmarks | planned |
| 4 | Experiments against an in-repo transformer | planned |
| 5 | Mamba-2 / SSD (optional) | planned |

There are no training results yet.

## Layout

```
mamba/
  config.py     model and run configs
  ssm_ref.py    reference scan: discretisation and recurrence, one time step at a time
  ssm_scan.py   fast chunked scan with hand-written backward (backend "fast")
  ssm.py        SelectiveSSM: parameters, initialisation, choice of scan backend
  block.py      RMSNorm, Mamba block, residual wrapper, per-layer recurrent state
  model.py      MambaLM: full-sequence forward() and one-token step()
  utils.py      seeding, RunLogger (JSONL + CSV, optional W&B)
tests/          CPU only, a few seconds in total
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
