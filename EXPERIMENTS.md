# EXPERIMENTS: run table and pass/fail criteria, fixed before any run

Frozen at the commit that adds this file (2026-12-11). **No experiment in this table had been run when it was written**; the only training so far is
smoke runs and benchmarks (REPORT.md section 5). Rules:

- Nothing below may be edited to fit a result. A change after the first run of an experiment is made as a dated entry in "Amendments" at the bottom, with the reason, and the original text stays.
- Every result reported in README or REPORT must name its experiment ID (E1-E6) and its run directory; results not in this table are labelled exploratory.
- Step counts, learning rates and the paper's own settings marked "unconfirmed" are my guesses; "not resolved" is a legitimate outcome of every claim.
- Costs are step times measured on one T4 (Jobs D and E) times the planned steps; session overhead is an allowance, not a measurement.
- Learnability check (before E1-E5): one seed per task at 10% of the planned steps, both models, about 0.2 GPU-h. A CPU diagnosis of the Job D smoke run
  (REPORT section 5) showed Mamba needs many more steps than the transformer at L=64 (300 steps: chance; 1000 steps: accuracy 0.31), so the check
  decides whether the step counts below must be raised; if so, that is an amendment and the new cost is stated before running.


## Measured step times, the basis of the costs (one Kaggle T4, fp16 AMP, optimiser step included, params matched within 3% except where noted)

| preset | batch x L | Mamba kernel (ms/step) | transformer (ms/step) | Mamba fast scan (ms/step) |
|---|---|---|---|---|
| induction heads, d=64, 2 layers | 8 x 256 | 8.4 | 8.9 | 48 |
| induction heads | 64 x 256 | 13.4 | 10.2 | 351 |
| selective copy L=512 | 64 x 512 | 25.7 | 18.9 | 679 |
| selective copy L=4096 | 16 x 4096 | 63.8 | 71.8 | 1419 |
| selective copy L=4096 (paper batch) | 64 x 4096 | 199 | 283 | 6018 |
| MQAR L=256 (vocab 65) | 64 x 256 | 12.6 | 9.9 | 341 |
| MQAR L=512 (vocab 129) | 32 x 512 | 13.7 | 10.7 | 342 |
| LM d=256, 4 layers, vocab 4096 | 32 x 512 | 118 | 88 | 2996 |

Each is the median of 8 steps after 3 warm-up steps, one run. The fast PyTorch scan is 22-30x slower than the kernel in training (5.8x for the smallest case, 8 x 256), so every
experiment uses `scan="kernel"`. These are single measurements on one machine type; steps/s will vary by session.
The 30 GPU-hour/week budget is counted below in GPU hours per run (two runs can go in parallel, one per GPU).

## Priority order

| # | Question | Config | Seeds | Steps | Est. GPU-h | Outputs |
|---|---|---|---|---|---|---|
| E1 | Does Mamba solve induction heads trained at L=256, and does it extrapolate in length better than a matched RoPE transformer? | d=64 (Mamba) / matched transformer, 2 layers, vocab 16, train L=256, batch 8, AdamW no wd, lr in {2e-4, 1e-3}; eval at L = 256 ... 16384 | 3 | 50,000 (paper's count **unconfirmed**) | 2 models x 2 lr x 3 seeds = 12 runs x ~7.2 min = 1.5, + eval 0.2 (a guess) = **1.7** | `runs/e1/*/metrics.jsonl`, eval-by-length table |
| E2 | Selective Copying (scaled down) | vocab 16, 16 tokens, 2 layers, d=64; (a) L=512 batch 64, (b) L=4096 batch 16; lr 1e-3 | 3 | 20,000 | (a) 6 runs x 6.3-8.6 min = 0.75; (b) 6 runs x 21-24 min = 2.3; **3.0** | metrics, final seq_acc |
| E3 | Which parts of selectivity matter? Ablations on the better of E1/E2 tasks | Mamba default vs selective delta/B/C off (each, and all three), conv off, d_state in {1,4,16}, delta range narrow, b_disc zoh | 3 | 25,000 (induction heads), 20,000 (selective copy L=512) | 10 configs x 3 seeds x (3.5 + 8.6 min) = **6.0** (halve by dropping selective copy: 1.75) | metrics; paired differences with `scripts/stats.py` |
| E4 | MQAR: capacity against number of pairs | L=256, pairs in {4, 8, 16, 32}, queries = pairs/2, d=64, 2 layers, Mamba vs matched transformer | 3 | 30,000 | 4 x 2 x 3 = 24 runs x ~5.7 min = **2.3** | accuracy against n_pairs |
| E5 | Language-model parity at small scale | d=256, 4 layers, vocab 4096 BPE, TinyStories subset of 100M tokens, L=512, batch 32 | 3 | 6,100 | 3 x (12 + 9 min) = **1.1** | validation loss, paired by seed |
| E6 | Generation cost | already measured once (below); repeat at d=512 and 1024 | - | - | 0.1 | table |

Total of E1-E6: about 14.2 GPU-hours (10.0 if E3 is induction heads only), plus about 30% for session start-up, evaluation and reruns (my allowance, not measured): **about 18 h (13 h) of the 30 h/week**.
E1, E2, E4 are the cheapest informative runs; E3 and E5 can slip to the next week.

### Scaling down Selective Copying: every change from the paper (setup from CLAUDE.md "facts already checked")

| item | paper | here | why |
|---|---|---|---|
| steps | 400K | 20K | at the paper's batch 64 and L=4096 one run is 22.1 h (Mamba) / 31.5 h (transformer) on a T4: 6 runs ~ 160 h, 5 weeks of budget |
| batch | 64 | 16 (L=4096), 64 (L=512) | memory/time |
| lr | 1e-4 | 1e-3 | shorter schedule; lr not tuned; this alone could change the outcome |
| L | 4096 | 4096 and 512 | 512 is the cheap version |
| token layout | not fixed by the text we have | ours (`mamba/data.py`) | **unconfirmed** |
Consequence: a failure to learn in 20K steps does not say Mamba cannot solve the task at 400K.

## What would count for and against each claim (fixed before running)

- **C1 (E1) Mamba extrapolates.** For: seq_acc >= 0.9 at L=4096 for all 3 seeds in the better lr, and the paired difference to the transformer at L=4096 positive with a 95% interval above 0.
  Against: any Mamba seed below 0.9 at 4096, or the transformer at least as good (interval includes 0 means "not resolved", not "equal"). Both models failing at L=256 means the step count is too small, not a finding.
- **C2 (E2) Selection is necessary for selective copying.** For: default >= 0.9 seq_acc while the all-fixed variant stays <= 0.5 for all seeds. Against: all-fixed variant >= 0.9. If neither reaches 0.9 in 20K steps: "not resolved at this budget".
- **C3 (E3) Which of delta, B, C matter.** Report each single-ablation paired difference to the default with 95% t-interval (4.30 x se for 3 seeds); intervals containing 0 are "not resolved". With 3 seeds only large effects (about 2 sd or more) can be resolved; say so.
- **C4 (E3) The convolution matters little / a lot.** Same rule; no prior expectation recorded beyond the paper's ablation (unconfirmed here).
- **C5 (E3) Exact ZOH B_bar versus the simplified form changes nothing measurable.** For "no difference": interval includes 0 AND is narrower than 0.05 in seq_acc; otherwise "not resolved".
- **C6 (E4) Mamba's MQAR accuracy falls with the number of pairs faster than the transformer's at fixed d=64.** Rule as C1, per n_pairs; no multiple-comparison correction, so with 4 settings one interval excluding 0 by chance is expected about 20% of the time: stated up front.
- **C7 (E5) Parity at small scale.** Paired validation-loss difference; "parity" is claimed only if the 95% interval lies within +-0.05 nats.
- **C8 (E6) Mamba's per-token cost does not grow with context, the transformer's does.** Measured already at d=256, 4 layers (REPORT.md section 5); repeat at larger widths.

## What is still guesswork

Step counts needed to solve each task (all of E1-E5; see the CPU diagnosis note above); the learning rate; the paper's own induction-heads step count; whether 3 seeds can resolve anything but large effects;
TinyStories loading and BPE training on Kaggle (the BPE test passed on Kaggle, the data download was not tried). A cheap check before E1-E5: one seed per task at 10% of the planned steps, both models, to see whether the loss moves at all (about 0.2 GPU-h in total, from the step times above; a full-length run per task would be 0.7 GPU-h for E1, E2a and E4 alone).

## Amendments

### Amendment 1 (2026-12-11, before any real run): learnability check

Evidence: `results/t4_learnability_check_job_f.json` (Job F, commit c2f09de, one seed, 10% of the planned steps, lr 1e-3; one T4, 583 s for the whole job).
Chance: E1 loss 2.708 / token accuracy 0.067; E2 2.639 / 0.071; E4 3.466 / 0.031. No non-finite loss, loss scale never below 2048 (no pipeline fault).

| check | model | steps | eval loss | token acc | trend |
|---|---|---|---|---|---|
| E1 induction L=256 | Mamba | 5000 | 0.000 | 1.000 | at chance until step 2000, then solved by 3000 |
| E1 induction L=256 | transformer | 5000 | 2.713 | 0.047 | **at chance throughout** |
| E2a selective copy L=512 | Mamba | 2000 | 2.418 | 0.171 | falling slowly (2.61 at 500, 2.42 at 2000) |
| E2a | transformer | 2000 | 1.342 | 0.379 | falling, flattening |
| E2b selective copy L=4096 | Mamba | 2000 | 2.639 | 0.075 | **flat at chance** |
| E2b | transformer | 2000 | 1.637 | 0.304 | falling, flattening |
| E4 MQAR L=256, 16 pairs | Mamba | 3000 | 2.859 | 0.151 | falling, flattening |
| E4 | transformer | 3000 | 2.544 | 0.152 | falling, flattening |

What follows (the specific numbers below are my judgment calls, fixed now because no real run has started):

1. **E1.** Mamba solves the task within 10% of the planned steps. The transformer did not leave chance, so a comparison of the two would measure the baseline's training, not the architecture.
   New precondition: before E1, train the transformer, one seed, 50,000 steps, at lr 2e-4 and at lr 1e-3 (2 runs, 14.8 min = 0.25 GPU-h from the measured 8.9 ms/step). If neither leaves chance (eval token accuracy > 0.15), E1 reports "transformer baseline did not learn at this budget" and C1 is "not assessable", not "Mamba extrapolates better"; the length-extrapolation numbers for Mamba alone are still reported as such.
2. **E2a.** 20,000 steps is replaced by **40,000** (loss was still falling at 2,000 steps; I cannot extrapolate how far, so this is a doubling, not an estimate of what is needed). Cost 3 x 17.1 min (Mamba) + 3 x 12.6 min (transformer) = 1.5 GPU-h (was 0.75).
3. **E2b.** Mamba did not move at all in 2,000 steps. Instead of fixing a larger count blindly (60,000 steps for six runs would be 6.8 GPU-h, over the 2-hour approval line), run **one pilot first**: Mamba, seed 0, 20,000 steps (21.3 min = 0.36 GPU-h).
   Rule fixed now: if its eval token accuracy at 20,000 steps is <= 0.10 (chance 0.071), E2b is not run at this budget and is reported as "Mamba did not leave chance on L=4096 Selective Copying in 20K steps at batch 16"; if > 0.10, the full six runs go ahead at 20,000 steps (2.3 GPU-h, as in the table), after asking for approval since the total exceeds 2 GPU-h.
4. **E4.** Both models leave chance (0.15 against 0.031) and flatten at the same accuracy; no change. The 10% check says nothing about whether 30,000 steps reaches the criteria of C6.
5. **E5** was not checked (its data path has never been run): unchanged, and a 10% check of it is required first.
6. The cost of the amendments is +1.4 GPU-h (0.25 + 0.75 + 0.36), giving about 15.6 h before the 30% allowance. C1-C8 are otherwise unchanged.

### Amendment 2 (2026-12-11, before any real run): E1 evaluation size, transformer fallback, exact run settings

**a. E1 evaluation size.** The monitoring evaluation during training scores 16 batches x 8 = **128 sequences** per evaluation, and induction heads has **one target token per sequence**, so
each of those accuracies is a proportion of 128: 95% Wilson interval 0.415-0.585 at 50% and 0.035-0.124 at chance (6.7%). That is fine for watching a loss curve and useless for the E1 tables.
Rule: **every E1 length-extrapolation evaluation (L = 256, 512, 1024, 2048, 4096, 8192, 16384) scores at least 1,000 fresh sequences per length and per model**, from the held-out `eval` split
(index-pure batches, so Mamba and transformer see the same sequences). Wilson 95% intervals for n = 1000: +-3.1 points at 50% accuracy (0.469-0.531), 0.880-0.917 at 90%,
0.982-0.995 at 99%, 0.053-0.084 at chance. Seed-to-seed spread is a separate source of variation and is handled by the paired t-intervals over 3 seeds (C1, C3).
Cost, an **estimate** (not measured; from the measured training throughput, assuming a forward pass costs a third of a training step): 32,512 tokens per sequence summed over the seven lengths,
so 32.5 M tokens per model, about 10 s for Mamba and about 1 min for the transformer (attention at L=16384 dominates), plus CPU data generation; about 0.2 GPU-h for all 12 E1 runs, the
figure already in the E1 row. Therefore **no length gets fewer than 1,000 sequences**. If the measured evaluation time at 16384 turns out to be over 5 minutes per model, a further amendment
must say which lengths get fewer sequences and what interval that gives, before the E1 runs.
The decisions below (the 0.15 threshold of Amendment 1 and the 0.10 of the E2b rule) are made on a larger evaluation than the monitoring one: **the final evaluation of the transformer precondition runs
scores 1,000 sequences** (sd at chance 0.8 points, so 0.15 is more than 10 sd above chance); the E2b pilot scores 256 sequences x 16 targets = 4,096 target tokens (sd at chance 0.4 points).

**b. Fallback for the transformer precondition.** Amendment 1's precondition runs the transformer for 50,000 steps at batch 8 and lr 2e-4 and 1e-3. One target per sequence at batch 8 is
8 supervised tokens per step, a weak training signal, and the paper reports its attention baselines only after 200K-400K steps (training length unconfirmed here). So:
if **neither** lr reaches final eval token accuracy > 0.15, run **one more transformer seed (seed 1) at batch 64, 50,000 steps, with the lr of the better of the two runs**
(better = higher final eval token accuracy on the 1,000 sequences; a tie goes to the lower eval loss). Cost: 50,000 x 10.2 ms (measured, batch 64, L=256) = 8.5 min = **0.14 GPU-h**.
Only if that run also stays <= 0.15 is C1 declared "not assessable". A batch-64 run of 200,000 steps would cost 0.57 GPU-h and is **not** covered by this amendment.
Whatever the outcome, E1's real transformer runs must use the batch size and step count of the first transformer configuration that left chance; if it is the batch-64 one, E1's table notes
that the transformer was trained with 8x the sequences per step and Mamba was not, and the cost of E1 is recomputed and stated before launching it.

**c. Settings of the two approved runs (fixed now so that the rules apply to exactly these).**
Transformer precondition: `TransformerLM` matched to Mamba d=64, 2 layers (2 heads; d_ff chosen by `match_to_mamba` within 3%), induction heads L=256 vocab 16, batch 8, 50,000 steps,
AdamW weight decay 0, betas (0.9, 0.95), warmup 100 steps then cosine to 10% of lr, grad clip 1.0, fp16 AMP, seed 0, lr 2e-4 and lr 1e-3 (two runs, one per GPU), eval every 2,500 steps.
E2b pilot: Mamba (scan = kernel) d=64, 2 layers, vocab 16, 16 tokens to memorise, L=4096, batch 16, 20,000 steps, lr 1e-3, weight decay 0.1, warmup 100, cosine to 10%, grad clip 1.0, fp16 AMP, seed 0,
eval every 2,000 steps on 256 sequences. Decision rules are exactly those of Amendment 1 (E1: > 0.15; E2b: <= 0.10 means not run further, > 0.10 means the six runs go ahead after asking for approval).
Estimated cost 0.25 + 0.36 = 0.61 GPU-h from measured step times (script timers will replace this).

### Amendment 3 (2026-12-11, before the runs it covers): equal batch for E1, E2b deferred, wording

**a. E1: both models train at batch 64.** Amendment 2b showed the batch-8 transformer cannot learn the task in 50,000 steps while the batch-64 one solves it by 10,000; to avoid a comparison confounded by unequal training signal,
*both* models train at batch 64. Design: 2 models x 2 learning rates {2e-4, 1e-3} x 3 seeds {0, 1, 2} = 12 runs, 50,000 steps each; every other setting as in Amendment 2c (induction heads L=256 vocab 16, weight decay 0, betas (0.9, 0.95),
warmup 100 then cosine to 10%, clip 1.0, fp16 AMP, Mamba d=64 scan=kernel, transformer d=64 with 2 heads and d_ff matched within 3%, evaluation every 2,500 steps on 1,024 sequences). Model initialisation seed and data seed are both the run seed,
so the two models of one seed see identical training and evaluation sequences (this is what makes the seed-paired differences meaningful). The one-seed batch-8 Mamba result of the learnability check (Job F: token accuracy 1.000 at 5,000 steps) and the batch-8 transformer
runs (Job G: chance) stay in the record as observations only; the batch-64 transformer run with seed 1 of Job H is also an observation and is not one of the 12.
*Length evaluation*: after training, each run's final weights are scored at L = 256, 512, 1024, 2048, 4096, 8192, 16384 on at least 1,000 fresh held-out sequences per length (as in Amendment 2a; the exact number, a multiple of the evaluation batch, is recorded and is
the same for both models and all seeds), with a Wilson 95% interval per run.
*Better learning rate per model*, fixed now so that it is not chosen on the extrapolation result: the lr with the higher mean accuracy over the 3 seeds at L=256; if the two means differ by less than 0.01, the lr with the lower mean evaluation loss at L=256. All four model/lr cells are tabulated.
*C1 is then applied exactly as written*: Mamba, at its better lr, has accuracy >= 0.9 at L=4096 in all 3 seeds, **and** the seed-paired difference (Mamba minus transformer, the transformer at its own better lr) in accuracy at L=4096 has a 95% t-interval (df = 2, 4.303) entirely above 0 -> "supported";
any Mamba seed below 0.9 at L=4096, or a paired interval entirely below 0 -> "against"; otherwise "not resolved". Accuracy here is token accuracy, which equals sequence accuracy for this task (one target per sequence).
Estimated cost: Mamba 13.4 ms/step x 50,000 = 11.2 min, transformer 10.2 ms/step x 50,000 = 8.5 min (9.1 min measured with evaluations in Job H), 6 runs of each = 2.0 GPU-h, plus the length evaluation (my estimate, about 12 minutes in all) = **2.2 GPU-h**.

**b. E2b deferred.** The six full E2b runs are not run. The 20,000-step pilot of Amendment 1 (Mamba, L=4096, one seed: token accuracy 0.247, sequence accuracy 0.000, chance 0.071) is an **observation, not a test of C2**.
C2 is assessed on **E2a only** (L=512) unless a later amendment reinstates E2b. E2a as in the table, as amended in Amendment 1: Selective Copying L=512 vocab 16 16 tokens, batch 64, **40,000 steps**, lr 1e-3, weight decay 0.1, warmup 100 then cosine to 10%, clip 1.0, fp16 AMP, Mamba and the matched transformer, seeds {0, 1, 2},
evaluation every 2,000 steps and finally on 1,024 sequences (Wilson interval half-width at most 3.1 points). Estimated cost 3 x 17.1 min + 3 x 12.6 min = **1.5 GPU-h**.
A logical consequence that must be recorded now: C2 as written compares the default model with the **all-fixed variant** (E3), which is not part of this batch. From E2a alone only its first condition can be evaluated, so the outcomes are fixed as:
(i) default Mamba has sequence accuracy >= 0.9 in all 3 seeds -> "the necessary condition of C2 is met; C2 itself is not assessed until the all-fixed arm is run"; (ii) otherwise -> "not resolved at this budget" (the sentence already in C2). Neither outcome supports or contradicts C2's claim that selection is necessary.
The Mamba-versus-transformer comparison on E2a (seed-paired difference of sequence accuracy, 95% t-interval) is reported as **exploratory**: no criterion of this file is attached to it.

**c. Differences from the papers, recorded and not changed** (REPORT.md section 6 has the table). (1) We use 100 warmup steps then cosine decay where the Mamba paper trains induction heads and Selective Copying at a constant learning rate. (2) E4 is an **"MQAR-style task"**: it differs from Zoology in query positions
(uniform, not a power law), the number of queries (E4 uses pairs/2, Zoology queries every pair), the pair counts ({4, 8, 16, 32} against {8, 16, 32, 64}), the vocabulary (65 against 8,192) and the data (fresh every step against a fixed 100,000-example set). It must never be described as a Zoology reproduction, in README, REPORT or anywhere else.
(3) The paper trains Mamba on induction heads for 204,800 steps; E1 uses 50,000.

**d. GPU budget rule for this batch.** E1 and E2a are run with both GPUs in parallel and the runs ordered seed by seed. The projected total is the sum of the script timers over both GPUs plus the estimates of runs not yet started. If it would pass **4.2 GPU-h** (estimate for the batch: 3.7), runs in progress are finished and no more are started; the report then says which cells are missing.
