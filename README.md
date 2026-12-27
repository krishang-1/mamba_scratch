# mamba_scratch

[![tests](https://github.com/krishang-1/mamba_scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/krishang-1/mamba_scratch/actions/workflows/tests.yml)

Mamba written from scratch in PyTorch and Triton, then tested against a matched transformer on small, pre-registered experiments.
Final release: [v1.2](https://github.com/krishang-1/mamba_scratch/releases/tag/v1.2) (the project is closed).

## 1. What is Mamba?

Mamba is a selective state space model: a sequence layer that reads tokens one after another and keeps a fixed-size running
state, instead of comparing every token with every earlier one as attention does. "Selective" means that how much each token
writes into the state, and how much the state forgets, is computed from the token itself. It was introduced by Gu and Dao
([Mamba, 2023](https://arxiv.org/abs/2312.00752)); Mamba-2 recast it as structured state-space duality (SSD) and made it faster
on GPUs (Dao and Gu, [Transformers are SSMs, ICML 2024](https://proceedings.mlr.press/v235/dao24a.html)).

## 2. How Mamba works

### Attention: every token looks back at every token

![Attention: each new token compares itself with every earlier token](docs/assets/01_attention.gif)

Each new token is compared with all the tokens before it, and their keys and values stay in memory. Doubling the length
doubles the memory and quadruples the work.

### Mamba: one running state

![Mamba: each token updates one fixed-size state](docs/assets/02_mamba.gif)

Each token updates a fixed-size state and moves on, so the work grows linearly with length and the memory does not grow.
Everything the model knows about the past has to fit in that state.

### Selectivity

![Selectivity: the step size is computed from each token](docs/assets/03_selective.gif)

The step size (delta) is computed from each token. A large step overwrites the state with the current token; a small one lets the
token pass through and leaves the state almost unchanged. This is how Mamba can keep "key is red" across a stretch of filler.

### The Mamba block

![Inside one Mamba block](docs/assets/04_block.gif)

The input is expanded and split in two paths: one goes through a short causal convolution and the selective scan (the memory),
the other through a SiLU gate; their product is projected back to the model width. The scan is the only step that mixes
information across time, and it is the part written as a Triton kernel here.

### Cost at scale

![Memory per generated token as the context grows](docs/assets/05_scope.gif)

When generating text, attention's key/value cache grows with the context, while Mamba's state stays the same size. **The curves
are illustrative, not measured.** The costs measured in this repository are in REPORT.md (sections 3, 5 and 29).

## 3. How we built it

- From scratch in PyTorch and Triton. The model code does not use `mamba_ssm`, `causal-conv1d` or Hugging Face model classes (a test checks the imports).
- A slow reference scan, one time step at a time (`mamba/ssm_ref.py`), is the ground truth for everything else.
- A fast PyTorch scan (chunked recursive doubling) with a hand-written backward pass: it matches the reference to 1e-10 in fp64 and 1e-5 in fp32, outputs and all gradients.
- Triton kernels, forward and backward: the Mamba-1 selective scan, and the Mamba-2 SSD scan tiled for the T4's shared memory.
- The Mamba block matches the official implementation with the same weights: outputs within about 3e-8 and gradients within 3e-7 (fp32, CPU; the official CPU reference scan, not its CUDA kernel).
- Everything ran on Kaggle's free Tesla T4 GPUs (and Kaggle CPU sessions for the CPU-only work).

## 4. Repository structure

```
mamba/            the package: reference scan, fast scan, Triton kernels, Mamba block and LM, Mamba-2 SSD, transformer baseline, data, training
scripts/          benchmarks, analysis of each experiment, make_all_tables.py, planted-bug scripts
kaggle/           builder for the Kaggle jobs that produced the results
tests/            CPU test suite; GPU tests skip without CUDA and Triton
results/          raw outputs of every run and the tables generated from them
docs/assets/      the explainer GIFs above
REPORT.md         the maths, the verification and every experiment, with what was not tested
EXPERIMENTS.md    the experiment plan and claims, fixed before the runs, and its dated amendments
```

## 5. Logical approach

- **Claims fixed in advance.** Nine claims (C1 to C9) and their pass/fail criteria were written in `EXPERIMENTS.md` before the runs; every later change is a dated amendment written before the runs it covers.
- **Decision rules.** Paired differences over seeds with 95% t-intervals: a difference whose interval includes 0 is "not resolved". Amendment 23 used a two-sided Fisher exact test on learned counts, with the number of seeds fixed beforehand.
- **Run health.** A run counts only if its parameters are finite at the end and its fp16 loss scale never fell below 1; failed runs are reported, never replaced.
- **Planted bugs.** After each stage, bugs were planted one at a time in a scratch copy to confirm that the tests catch them; survivors led to stronger tests.
- **Traceable numbers.** `scripts/make_all_tables.py` regenerates every results table from the raw runs, and a test checks that every decimal in this README appears in one of them.

## 6. Practical approach's results

Tiny models (d = 64 or 256, 2 to 4 layers), one GPU type (T4), 3 seeds per cell unless stated. Details in REPORT.md section 15.

| Claim | Result | Status |
|---|---|---|
| C1 Mamba extrapolates in length (induction heads) | at L=4096, 0.473 / 0.935 / 0.793 (all three needed at 0.9 or above); still far above the transformer, +0.671 +- 0.607 | against |
| C2 Selection is necessary (Selective Copying) | default 1.000 in 3 of 3 seeds; delta, B and C all fixed: 0.000 in 3 of 3 | for, one task |
| C3 Which of delta, B, C matter | every variant at the ceiling on induction heads | not resolved |
| C4 The convolution matters | 0.930 / 0.487 / 0.916 against 1.000; interval includes 0 | not resolved |
| C5 Exact ZOH changes nothing | both forms at the ceiling | uninformative |
| C6 Mamba's MQAR accuracy falls faster with pairs | no setup tests it across pair counts; at 16 pairs Mamba learned in 7 of 11 runs, the transformer in 1 of 11 (Fisher p = 0.0237) | no reading |
| C7 Parity at small scale (TinyStories) | validation loss -0.062 +- 0.018 nats, Mamba lower; one dataset, one size | resolved difference; parity not claimed |
| C8 Per-token cost | d=256, 4 layers | measured once |
| C9 Selective delta helps length generalisation | +0.474 +- 0.414 at L=4096, fresh seeds, pre-registered | for, one task |

| Engineering check | Result |
|---|---|
| Fast scan against the reference | 1e-10 (fp64), 1e-5 (fp32); 38 planted bugs, all caught |
| Block against the official implementation | outputs about 3e-8, gradients 3e-7 (fp32, CPU) |
| Mamba-1 Triton kernel, one T4 | 153 GPU tests passed; 32 planted bugs: 28 caught, 4 survived and were classified by hand (REPORT section 3) |
| Mamba-1 kernel launch tuning | scan 21% / 11% faster at the E1 / E5 shapes (scan alone) |
| Mamba-2 SSD Triton kernel, one T4 | 38 of 38 GPU tests after bug B22; 49 of 49 planted bugs caught |
| SSD kernel speed (fp32, b 2, 8 heads of 64, chunk 64, forward + backward, L = 4096) | 1.54x faster than the PyTorch chunked form at d_state 16; slower at d_state 64 (0.80x) |
| Cost of the B14 fix | Mamba training steps 12% to 18% slower |

## 7. Findings / conclusion

- **Amendment 23 (16-pair MQAR):** Mamba learned in 7 of 11 runs, the transformer in 1 of 11 (Fisher two-sided p = 0.0237): **resolved under these settings, not a C6 verdict**. The learning rate was chosen on one transformer pilot run, and the transformer's 1 of 11 suggests it does not suit the transformer, so this is about these settings, not about which architecture can solve MQAR.
- **fp16 bugs found by failed runs:** B14, an fp16 overflow of the gated product in the Mamba mixer (6 of 9 Mamba runs failed numerically before the fix, 0 of 9 after), and B15, PyTorch's `GradScaler` writing NaN into the weights at a vanishing loss scale.
- **B22 in the SSD kernel:** a term with no gradient entered the backward pass twice with opposite signs, leaving rounding where the exact answer is 0; found because one GPU test failed, fixed without loosening any tolerance.
- **Runs are not deterministic on the T4:** two copies of the same configuration gave different training losses within 1,000 steps (REPORT section 31), so variation between seeds includes run-to-run variation.
- **Billing:** a Kaggle session with two T4s is charged once, by wall-clock; CPU-only sessions are not charged to the GPU quota.

## 8. Scope for further research

None of this was run.

- **C6 overall:** accuracy at several pair counts under one setup in which both models learn.
- **C6 at 64 pairs:** a 90,000-step run would take about 2,900 s (Mamba) and 2,800 s (transformer) on one T4 (an estimate).
- **A transformer learning-rate sweep for MQAR** (and one for Mamba); every 16-pair run used one rate, picked on one transformer pilot.
- **Why power-law query positions make the Zoology MQAR format learnable**, and whether that holds for Mamba and at 16 pairs.
- **C3 to C5** on a task below the ceiling; **why Mamba extrapolates less than the paper** (untested beyond step count).
- **Other GPUs and Triton versions**; the SSD kernel in a model; the source of the non-determinism.
- **Larger models** and the papers' step counts.

## 9. Misc

**Run the CPU tests** (Windows, `cmd.exe`):

```
python -m venv .venv
.venv\Scripts\activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip install tokenizers==0.23.3
python -m pytest
```

About 6 minutes; GPU tests skip without CUDA and Triton, and `tests/test_external_reference.py` skips without `mamba_ssm`.
On Linux, activate with `source .venv/bin/activate`. CI (GitHub Actions) runs the CPU suite and the table check on every push.

**Regenerate every results table** and compare with the committed ones (exit code 0 if all are unchanged):

```
.venv\Scripts\python.exe scripts\make_all_tables.py
```

**GPU requirements.** A CUDA GPU with Triton. Tested only on Kaggle Tesla T4s (sm_75, Triton 3.6.0, torch 2.11.0+cu130); other GPUs and
Triton versions are untested. fp16 with loss scaling (the T4 has no bf16).

**Licence.** MIT ([LICENSE](LICENSE)).

**Papers.** Albert Gu and Tri Dao, *Mamba: Linear-Time Sequence Modeling with Selective State Spaces*, 2023, [arXiv 2312.00752](https://arxiv.org/abs/2312.00752).
Tri Dao and Albert Gu, *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*, ICML 2024,
[proceedings](https://proceedings.mlr.press/v235/dao24a.html).

**More.** [REPORT.md](REPORT.md) (evidence, verification, limitations; section 15 is the claims table), [EXPERIMENTS.md](EXPERIMENTS.md) (plan and amendments),
[PROJECT_LOG.md](PROJECT_LOG.md) (decisions).
