# mamba_scratch

[![tests](https://github.com/krishang-1/mamba_scratch/actions/workflows/tests.yml/badge.svg)](https://github.com/krishang-1/mamba_scratch/actions/workflows/tests.yml)

Mamba ([Gu & Dao, 2023](https://arxiv.org/abs/2312.00752)) written from scratch in PyTorch, with the evidence for what
works and what was not tested. It contains the selective state space layer, the Mamba block and a small language model, each checked
against a slow reference scan; a chunked PyTorch scan with a hand-written backward; a Triton scan kernel; Mamba-2 (SSD) reference
forms and an SSD Triton kernel; and a matched RoPE transformer. Nine claims were tested with tiny models on Kaggle T4s, under criteria fixed in
`EXPERIMENTS.md` before the runs, with every later change a dated amendment. Two fp16 bugs found through failed runs (B14, B15) were fixed
before the comparisons were repeated. The project is closed at tag `v1.2`; the claims table below is final.

- **Results:** [REPORT.md](REPORT.md) (section 15 is the claims table; section 14 lists the amendments). **Plan and amendments:** [EXPERIMENTS.md](EXPERIMENTS.md). **Decisions:** [PROJECT_LOG.md](PROJECT_LOG.md).
- **CPU tests** (Windows `cmd.exe`, after the set-up under "Run the tests"): `.venv\Scripts\python.exe -m pytest` (about 6 minutes; GPU tests skip without CUDA and Triton).
- **Regenerate every results table** from the raw run outputs in `results/` and compare with the committed ones: `.venv\Scripts\python.exe scripts\make_all_tables.py` (exit code 0 if all are unchanged; CI runs it on every push).
- **GPU:** the Triton kernels need a CUDA GPU and Triton. They were tested on Kaggle Tesla T4s only (sm_75, Triton 3.6.0, torch 2.11.0+cu130); other GPUs and Triton versions are untested. fp16 with loss scaling, no bf16.

The model code does not use `mamba_ssm`, `causal-conv1d` or Hugging Face model classes. MIT licence ([LICENSE](LICENSE)).

## Results by claim (one screen; details in REPORT.md section 15)

Criteria were fixed in EXPERIMENTS.md before the runs; every change is a dated amendment. Tiny models (d=64 or 256, 2 to 4 layers), one GPU type (T4), 3 seeds unless stated.

| Claim | Reading | In one line |
|---|---|---|
| C1 Mamba extrapolates in length (induction heads) | **against** | at L=4096, 2 of 3 seeds below 0.9 (0.473 / 0.935 / 0.793); still far above the transformer (+0.671 +- 0.607); at 3x the steps still not (0.612 / 1.000 / 0.419; exploratory, REPORT section 24) |
| C2 Selection is necessary (Selective Copying) | **for**, one task | default 1.000 in 3 of 3 seeds, delta/B/C all fixed 0.000 in 3 of 3 |
| C3 Which of delta, B, C matter | not resolved | induction heads at L=256 is at the ceiling for every variant |
| C4 The convolution | not resolved | 0.930 / 0.487 / 0.916 against 1.000; interval includes 0 |
| C5 Exact ZOH changes nothing | uninformative | both at the ceiling |
| C6 Mamba's MQAR accuracy falls faster with pairs | **no reading** (no verdict across pair counts) | our original format: neither model learned it. Zoology format: 4 pairs not resolved (-0.005 +- 0.011). 16 pairs, lr 3e-3: 3 seeds (A22) not resolved (+0.324 +- 2.848). Then 11 seeds per model (A23, REPORT section 31): **resolved at 16 pairs under these settings** (Fisher p = 0.0237; Mamba learned 7 of 11, 0.636 [0.308, 0.891]; transformer 1 of 11, 0.091 [0.002, 0.413]). Not a C6 verdict: the rate was picked on one transformer pilot and seems poor for the transformer |
| C7 Parity at small scale (TinyStories) | resolved difference, Mamba lower; parity not claimed | -0.062 +- 0.018 nats; one dataset, one size, pilot-picked learning rates |
| C8 Per-token cost | measured once | d=256, 4 layers (REPORT.md section 5) |
| C9 Selective delta helps length generalisation (pre-registered) | **for**, one task | +0.474 +- 0.414 at L=4096, fresh seeds 3 to 7; lower end +0.060 |

What is not shown: anything at scale, on other GPUs or Triton versions, or with the papers' step counts; Mamba-2 speed beyond one T4 at the benchmark's shapes; a reading of C6. Runs of one configuration are not reproducible bit for bit on the T4 (REPORT section 31), so differences between seeds include run-to-run variation.

## Status

| Phase | Content | State |
|---|---|---|
| 0 | Configs, seeding, run logging, test set-up | done |
| 1 | Reference selective scan, Mamba block, recurrent `step()` | done |
| 2 | Fast scan in PyTorch (`mamba/ssm_scan.py`), tested against the reference on CPU | done |
| 3 | GPU kernel (Triton): forward and backward. Written; correctness and a benchmark on one Kaggle T4 (see REPORT.md / PROJECT_LOG.md for the exact runs) | done on one T4, not elsewhere |
| 4 | Experiment code: transformer baseline, synthetic tasks, training loop, ablation switches, statistics, benchmarks. CPU-tested | done |
| 4b | E1 and E2a, 18 runs on Kaggle T4s (REPORT.md section 7; Job I) | 6 of 9 Mamba runs failed numerically (fp16), no transformer run did; those Mamba results are superseded by 4c |
| 4c | Bug B14 (fp16 overflow of the gated product in the Mamba mixer): diagnosis, fix, tests, speed cost (12% to 18% slower Mamba training steps); the 9 Mamba runs repeated with the fix (REPORT.md section 9; Job J) | fix done and tested; **0 of 9 repeated runs failed numerically** (one machine type, one Triton version) |
| 4d | E3 (ablations): all-fixed arm on Selective Copying (Job L, REPORT.md section 10) and the ablation grid on induction heads (Job M, REPORT.md section 12) | all-fixed arm: C2 "for" on one task; grid: **at the ceiling, C3 to C5 not resolved** |
| 4e | E4 (MQAR-style associative recall, 24 runs; Job K, REPORT.md section 11) and a learning-rate pilot (Amendment 13, section 22) | all runs healthy; **neither model learned the task, so no C6 reading** |
| 4f | E5 (language-model parity at small scale, TinyStories; REPORT.md section 19) | all 6 runs healthy; **C7: resolved difference, Mamba lower; parity not claimed** (one dataset, one size, pilot-picked learning rates) |
| 4g | Exploratory length evaluation of the E3 induction-heads checkpoints (REPORT.md section 20), then the pre-registered test C9 (Amendment 14, section 23) | **C9 "for"** on one task: selective delta helps length generalisation (fresh seeds 3 to 7) |
| 4h | E1 Mamba at 3x the steps (Amendment 15, section 24, exploratory) and kernel launch tuning on the T4 (Amendment 16, section 25) | 3x the steps: still not every seed at 0.9 at L=4096 (C1 unchanged); kernel default BD 64, 4 warps (scan 21% / 11% faster at the E1 / E5 shapes, scan alone) |
| 4i | E4 redone in the Zoology query format at 4 and 16 pairs (Amendments 17 and 18, section 26; jobs r and s, 12 runs) | all runs healthy; both models learn 4 pairs (**C6 at 4 pairs: not resolved**), neither learns 16 (not assessable): **still no C6 reading** |
| 4j | MQAR at 16 pairs, transformer at 3 learning rates and 3x the steps, then one Mamba run (Amendment 19, section 27; job a19, seed 0; exploratory pilot, not a test of C6) | all 4 runs healthy; transformer learns 16 pairs at 3e-3 only (sequence accuracy 1.000); Mamba at 3e-3: 0.985 |
| 4k | Which MQAR format difference matters: the three crossed, transformer only, 2 seeds, CPU, 4 pairs (Amendment 20, section 28; exploratory) | power-law query positions sufficient and necessary in both seeds (without them at most 0.565 token accuracy); the other two differences neither |
| 4l | C6 at 16 pairs, lr 3e-3, 90,000 steps, fresh seeds 1 to 3 (Amendment 22, section 30) | all 6 runs healthy; not resolved; each run learned or stayed stuck |
| 4m | How often each model learns 16-pair MQAR, 11 fresh seeds per model, n fixed in advance (Amendment 23, section 31) | all 22 runs healthy; **resolved under these settings** (Mamba 7 of 11, transformer 1 of 11); not a C6 verdict |
| 4n | The MQAR format ablation with six more seeds (Amendment 25, section 33; exploratory, CPU) | the format gap reproduces in 6 of 8 seeds, power-law positions sufficient and necessary in all six; seeds 4 and 7 are exceptions |
| 5 | Mamba-2 / SSD: three reference forms on CPU, tested equal. No speed claims | done (reference only) |
| 5b | Mamba-2 / SSD Triton kernel, forward and backward, tiled for the T4 (REPORT.md section 29; jobs ssd and ssdb) | on one T4: 38 of 38 GPU tests pass after bug B22 (37 of 38 before it, under the rule set before that run); 49 of 49 planted bugs caught; faster than the PyTorch chunked form at d_state 16, slower at d_state 64 for long sequences; no model trained with it |
| 5c | SSD kernel tile sweep on one T4 (Amendment 24, section 32) | null result: no setting faster than the default in every benchmark cell, default kept; the three 64 x 64 settings do not fit the T4's shared memory |

Benchmarks and smoke runs are in REPORT.md sections 2, 3 and 5. E6 has been measured once only (REPORT.md section 5); E2b is deferred. Amendments 12 to 25: REPORT.md sections 21 to 33 (the amendments table is REPORT.md section 14).

## E1 and E2a results (3 seeds per cell, fp16, one Kaggle T4 session each; Mamba from the repeat with the B14 fix, transformer from Job I)

![E1: accuracy against evaluation length](results/e1_accuracy_vs_length_rerun.png)

**E1, induction heads, trained at L=256 for 50,000 steps, evaluated up to L=16,384.**
- Criterion C1 as pre-registered, applied literally: **"against".** Mamba at the learning rate the rule picks (1e-3) scored **0.473 / 0.935 / 0.793** at L=4096 (seeds 0 / 1 / 2);
  C1 needs all three at 0.9 or above, and two seeds are below. At the other learning rate (2e-4) the three values are 0.714 / 0.821 / 0.902, the same reading.
- Next to it, the paired difference at L=4096, Mamba minus transformer (transformer at its better lr, 2e-4, at chance: 0.071 / 0.056 / 0.062): **+0.671 +- 0.607** (95% t-interval, 3 seeds), so the difference is resolved and Mamba is higher.
  The plot shows both learning rates of both models. Both models solve L=256 at lr 2e-4 (Mamba 1.000 in 3 of 3 seeds; transformer 0.969 / 1.000 / 1.000); the transformer at lr 1e-3 solved it in 1 of 3 seeds.
- Why Mamba falls short of the length extrapolation the paper reports is **not known**. Differences from the paper's setup that could contribute, **all untested**: 50,000 steps against the paper's 204,800
  (confirmed from the paper, REPORT.md section 6); batch 64 against 8 (batch 8 did not train the transformer at all here, Amendment 2b); a 100-step warmup plus cosine schedule against the paper's constant learning rate;
  model size (2 layers, D=64 here; the paper's Mamba is also D=64, but its attention baselines are D=128). Other causes are possible, including this implementation.

**E2a, Selective Copying at L=512, 40,000 steps.** Mamba reached sequence accuracy 1.000 in **3 of 3 seeds after the fix, against 1 of 3 before it** (the other two Job I runs failed numerically). The transformer got 0.993 / 0.971 / 0.982; the paired
difference Mamba minus transformer (exploratory, no criterion attached) is +0.018 +- 0.028, **not resolved**. Criterion C2 has a necessary condition (default Mamba at 0.9 or above in all seeds), and it is **met**. **C2 reads "for"** (Amendment 7b, rule written before the all-fixed data existed). Scope: one task (Selective Copying at L=512), one learning rate (1e-3), 3 seeds, all runs numerically healthy.
With delta, B and C all fixed, sequence accuracy is **0.000 in every seed** (token accuracy about 0.6: 0.636 / 0.600 / 0.620), against 1.000 in every seed for default Mamba. This does not say which of the three selective parts matters (C3, option A), and it was not tested on other tasks, learning rates or machines.

Numerical health, per run, and the fp16 headroom log are in REPORT.md section 9.1 and `results/e1_e2a_rerun_tables.md`. Not tested: other GPUs or Triton versions, the paper's step counts.

## E3 and E4 results (REPORT.md sections 10 to 12; every run numerically healthy)

**E3, ablations on induction heads (L=256, 25,000 steps, lr 1e-3, 10 Mamba variants x 3 seeds; Amendment 7).** The task is at the ceiling: the default and 8 of the 9 variants reach sequence accuracy 1.000 in all 3 seeds, so every
paired difference is 0.000 with a zero-width interval and the pre-registered reading is **"not resolved" for C3 (delta, B, C each)**. That is a statement about this task, not about delta, B and C: the **all-fixed model reaches 1.000 on induction heads
but 0.000 on Selective Copying** (above), so whether selection matters depends on the task. C4 (no convolution): 0.930 / 0.487 / 0.916 against 1.000; the paired difference is -0.222 +- 0.625, **not resolved**; the direction (lower in all three seeds)
is an observation, not a finding. C5 (exact ZOH against the official delta*B): the interval is zero-width and includes 0, so the literal rule ("includes 0 and narrower than 0.05") reads "no difference", but that reading is **uninformative**, because both forms sit at the
ceiling where even the all-fixed model cannot be told from the default. Amendment 7 named the ceiling as a risk. A task or step count below the ceiling would be needed; not run.

**E4, MQAR-style recall (4, 8, 16, 32 pairs, L=256, 30,000 steps, lr 1e-3 for both models, 3 seeds; Amendment 6).** Neither model learned the task in 23 of the 24 runs (sequence accuracy 0.000 to 0.057; one transformer run at 4 pairs reached 1.000, its sibling seeds did not).
All paired differences Mamba minus transformer are "not resolved", and **there is no reading of C6**: a task neither model solves cannot rank them. A diagnostic pilot (Amendment 13, REPORT.md section 22; not a test of C6) tried 3 learning rates (3e-4 to 3e-3) at 4 and 8 pairs, seed 3, 6,000 steps: no run of either model left the plateau (best transformer sequence accuracy 0.052 at 4 pairs), so no redo in our format was drafted. On the CPU (transformer only, 4 pairs, 3,000 steps, one seed at L=256) the Zoology format was learned at L=256 (query accuracy 1.000) and ours was not (0.356); both were learned at L=64 (REPORT.md section 17). The run total passed its 3.9 GPU-h cap by 0.9% (REPORT.md section 11).

**E4 in the Zoology query format (Amendments 17 and 18, REPORT.md section 26).** Same models and settings, every pair queried, 4 and 16 pairs, 3 seeds, all 12 runs healthy. **At 4 pairs both models learn the task**: Mamba 0.999 / 0.995 / 0.990, transformer 1.000 in every seed; C6's rule gives **"not resolved"** (difference -0.005 +- 0.011). **At 16 pairs neither learns it** (0.000 in every run): "not assessable". So the original format, not the models, kept E4 off the task at 4 pairs, and C6 (Mamba's accuracy falls faster with pairs) still has no reading. Two exploratory follow-ups (2026-12-25, neither a test of C6): with 3x the steps the transformer learns 16 pairs at lr 3e-3 (not at 3e-4 or 1e-3), and one Mamba run at those settings reaches 0.985 (seed 0, REPORT.md section 27); and on CPU at 4 pairs, of the three format differences only the power-law query positions decide whether the transformer learns the task (2 seeds, REPORT.md section 28). The completion runs (seed 2 at 4 pairs) were decided after seeds 0 and 1 were seen.

## E5 result and the exploratory length evaluation (REPORT.md sections 19 and 20)

**E5, language-model parity at small scale (Amendments 5, 8, 10).** TinyStories with a 4,096-token BPE, Mamba and the matched transformer at about 2.8M parameters (d=256, 4 layers), 6,100 steps at batch 32 x 512 tokens, 3 seeds, fp16, every run healthy.
Each model trained at the learning rate its own pilot picked (Mamba 1e-2, transformer 3e-3). Validation loss, Mamba minus transformer: **-0.062 +- 0.018 nats** (95% t-interval, 3 paired seeds: -0.080 to -0.045).
**C7 as written: a resolved difference, Mamba lower; parity (the whole interval within +-0.05) is not claimed.** This holds under three conditions: **one dataset, one model size, and learning rates picked by one-seed 610-step pilots** with a coarse grid, so the two models may be tuned unequally well.
A finer, symmetric grid around both picks (Amendment 12, REPORT.md section 21) changed neither pick, so this reading stands; the transformer's next rate down (2e-3) missed the 0.01-nat tie rule by 0.0003 nats. Nothing here says anything about larger models, longer training or other data.

**Exploratory length evaluation (Amendment 11), a hypothesis and not a finding.** The 30 induction-heads checkpoints of E3 (trained at L=256) were evaluated at L up to 16,384. This was decided after the L=256 ceiling was seen, with 10 variants x 4 lengths x 3 seeds and no correction for multiple comparisons.
Beyond the training length, the model without selective delta scored lower than the default at L=4096 (0.268 / 0.332 / 0.131 against 0.658 / 1.000 / 0.994), and so did the all-fixed model, while dropping selective B or C did not lower the mean.
The no-delta observation was then pre-registered as **C9 (Amendment 14): default against no-delta at L=4096, on fresh seeds 3 to 7** (the seeds above do not count). **Result: "for"**: default minus no-delta **+0.474 +- 0.414** (95% t-interval, +0.060 to +0.889; default higher in 5 of 5 seeds), all 10 runs healthy (REPORT.md section 23). The lower end is close to 0 and the default itself varies a lot between seeds (0.34 to 1.00). The secondary lengths (1024, 16384) point the same way but are not resolved. Scope: one task, training length 256, lr 1e-3, d=64; no-delta also has 3% fewer parameters.

## Not done / future work (none of it run; the project closed at v1.2)

- **C6 overall:** a verdict needs accuracy at several pair counts under one setup in which both models learn; there is none. At 16 pairs only the success-rate comparison at one learning rate exists (Amendment 23).
- **C6 at 64 pairs:** not run (the budget rule stopped it in Amendment 22). A 90,000-step run would take about 2,900 s (Mamba) and 2,800 s (transformer) on one T4 alone (an estimate from a 200-step timing, REPORT section 31).
- **A transformer learning-rate sweep for MQAR** (and one for Mamba): every 16-pair run used lr 3e-3, picked on one transformer pilot run; the transformer's 1 of 11 suggests it does not suit the transformer.
- **Why power-law query positions make the Zoology format learnable** (Amendments 20 and 25: CPU, transformer, 4 pairs; two seeds of eight are exceptions), and whether that holds for Mamba and at 16 pairs.
- **C3 to C5** need a task below the ceiling: every variant reached 1.000 on induction heads.
- **Length extrapolation (C1):** why Mamba extrapolates less than the paper reports is untested beyond step count (Amendment 15).
- **E2b** (Selective Copying at L=4096) and **E6** beyond its one measurement.
- **Run-to-run non-determinism on the T4:** its source is not identified.
- **SSD kernel:** per-shape tile choices (one default was kept, Amendment 24); other GPUs and Triton versions; use in a model.
- **Kernel launch setting:** tuned for the scan alone at two shapes on one T4; its effect on a training step and on other GPUs is not measured. The cause of the Job I E2a failures is not diagnosed.
- **Larger models** and the papers' step counts.

## Layout

```
mamba/
  config.py     model and run configs
  ssm_ref.py    reference scan: discretisation and recurrence, one time step at a time
  ssm_scan.py   fast chunked scan with hand-written backward (backend "fast")
  ssm_lanes.py  per-lane CPU specification of the GPU kernel
  ssm_triton.py Triton kernel (backend "kernel"; needs a CUDA GPU)
  ssd_ref.py    Mamba-2 state-space duality, three reference forms
  ssd.py        chunked SSD scan (the SSD kernel's ground truth) and the SSD backend registry
  ssd_spec.py   CPU specification of the SSD kernels, hand-written backward
  ssd_triton.py SSD Triton kernel (needs a CUDA GPU)
  baseline.py   transformer baseline (RMSNorm, RoPE, SwiGLU, KV cache)
  data.py       synthetic tasks, text and BPE data
  train.py eval.py   training loop (fp16 AMP, resumable) and evaluation
  ssm.py        SelectiveSSM: parameters, initialisation, choice of scan backend
  block.py      RMSNorm, Mamba block, residual wrapper, per-layer recurrent state
  model.py      MambaLM: full-sequence forward() and one-token step()
  utils.py      seeding, RunLogger (JSONL + CSV, optional W&B)
tests/          CPU tests run in about 6 minutes; tests marked `gpu` need CUDA and Triton and are skipped otherwise
scripts/        benchmarks, statistics, CPU smoke runs
results/        raw outputs of the Kaggle T4 runs that the numbers in REPORT.md come from
kaggle/         builds private Kaggle jobs (one code file with the package embedded)
REPORT.md       the maths, the verification and the experiments
EXPERIMENTS.md  the frozen run plan and its dated amendments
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
compares the scan and the block with the official package, and is skipped when `mamba_ssm` is not installed. The BPE tests need the optional
package `tokenizers` below version 1.0 (1.0 removed `tokenizers.trainers`; tested with 0.23.3: `python -m pip install tokenizers==0.23.3`); without it they are skipped.
CI (GitHub Actions, `.github/workflows/tests.yml`) runs the CPU suite and `scripts/make_all_tables.py` on every push.

## Use

A small CPU demo, `notebooks/demo.ipynb` (under a minute), builds a `MambaLM`, compares the full forward pass with step-by-step generation, and shows the scan backends agree; `tests/test_notebook.py` reruns it with the test suite.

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
