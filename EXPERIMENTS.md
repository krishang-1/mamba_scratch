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


### Amendment 4 (2026-12-14, written AFTER the Job I results and the B14 diagnosis; approved 2026-12-14, before the runs it covers): repeat the Mamba runs with the fp16 fix

**This amendment was written after seeing results.** What Job I showed (REPORT.md section 7): 6 of the 9 Mamba runs failed numerically by the health rule below, so the literal outputs "C1 against" and "C2 not resolved" do not test the claims. (The sixth, E1 lr 2e-4 seed 0, learned the task before its loss scale fell below 1; the rule flags it anyway, on purpose.) What the diagnosis showed (REPORT.md section 8): in the E1 run that was reproduced, the first non-finite value was one element of the fp16 product `y * silu(z)` in the second block (66,818 against fp16's 65,504). The fix keeps that product, the scan input and `out_proj` in fp32 (`MambaMixer._gated_out`).
Not shown: whether the E2a failures have the same cause (their gated product was growing, 5,704 to 19,472 in 900 steps, but no overflow was observed). So the repeat below tests the fix; it does not assume it works.

**a. Health rule, part of the criteria from now on.** A run is *numerically failed* if its parameters are non-finite at the end or its fp16 loss scale fell below 1 at any logged point (`scripts/run_health.py`, tested). C1 and C2 are applied to a cell (Mamba at one lr, or E2a Mamba) **only if all 3 of its seeds pass**. If any seed fails, the outcome for that cell is "not assessable: numerical failure in k of 3 seeds", reported together with the literal output the criterion would have given. A failed run is never counted as support or as evidence against. This applies symmetrically to the transformer runs (none failed in Job I). It does not change C1, C2 or the better-lr rule when all seeds pass. The better lr is chosen by the Amendment 3 rule on all runs of the model, and the health of that cell gates C1 (`scripts/analyze_rerun.py`, tested). A run that is stopped by the rule in d below counts as failed.

**b. Runs repeated: the 9 Mamba runs, nothing else.** E1: Mamba at lr 2e-4 and 1e-3, seeds 0, 1, 2 (6 runs); E2a: Mamba, seeds 0, 1, 2 (3 runs); every setting as in Amendments 2 and 3, with the fixed code. **The 12 transformer runs are not repeated.** The fix is in `MambaMixer` only; `baseline.py` shares `RMSNorm` (unchanged), and `data.py` and `eval.py` are unchanged. `train.py` changed in two ways (item d and e), neither of which can change a run whose loss scale stays at 1 or above and whose parameters stay finite: the stop rule acts only below a loss scale of 1 (the lowest scale of any transformer run in Job I was 130), and the headroom probe only reads (a test shows the weights after training are bit-identical with and without it). So the Job I transformer runs would be the same experiment and are kept. The Job I Mamba runs stay in the record as pre-fix observations (REPORT.md section 7) and are not pooled with the new ones.

**c. Order and stop rule.** Two lanes, one per GPU. The first two runs are E1 Mamba lr 1e-3 seed 1 and E2a Mamba seed 0, the two that failed earliest in Job I. If either is numerically failed (a crashed run counts as failed), no further run is started (runs in progress finish), the failure is reported, and nothing else is claimed. Otherwise the remaining 7 runs follow seed by seed. The projected-total rule of Amendment 3d applies with the cap below. Note for reading the result: in the diagnosis the old code did not fail again in a from-scratch re-run of the same config for 6,612 steps (REPORT.md section 8.2), so a healthy first pair is weak evidence that the fix works; the headroom log (e) is the other evidence.

**d. Finding about the NaN weights, and the `train.py` stop rule (REPORT.md section 8.6).** The three NaN-weight runs of Job I are the three whose loss scale reached exactly 0. Measured on the CPU, at a loss scale of 1e-40 or less `GradScaler` reports found_inf = 0 although the unscaled gradients are NaN (0 * inf), and the optimizer step then writes NaN into every weight; at 1e-38 and above it does not. So the skip is not broken for overflowing steps: the weights were destroyed by a collapse that the old loop let run (scale halving on every step for 140 or more steps). Not shown: that the CUDA GradScaler behaves the same (Job J checks this first, in seconds) and a natural replay of a streak (started, not completed). Fix: `train()` stops with finite weights when the loss scale is below 1 (checked on entry and every 50 steps), evaluates and saves those weights and logs `stopped_loss_scale_below_1`; the run is then failed by rule a. Nothing is skipped or hidden. This is a change to code shared with the transformer runs; it cannot change a run whose scale stays at 1 or above (tested), and no transformer run in Job I came near it (lowest scale 130).

**e. Headroom log.** Every 500 steps every rerun logs the largest |value| of each module output (this covers the `in_proj` output, the convolution output, `x_proj` and `dt_proj`, the scan output, the residual blocks, the final norm), of the input of each `out_proj` (the gated product) and of the logits, with its dtype, as a fraction of 65,504 (`HeadroomProbe`, `fp16_headroom` rows of `metrics.jsonl`). `scripts/run_health.py` flags a run whose largest **fp16** tensor passed 0.5; fp32 tensors are reported apart (a value above 1.0 there is one that would not have fitted in fp16). The flag is a warning, not part of the failure rule in a.

**f. Cost (estimate).** Job I script times of the 9 Mamba runs: 4,096 s (E1, 6 runs) + 3,176 s (E2a, 3 runs) = 7,272 s = 2.02 GPU-h. The fix makes a Mamba step 1.12 times slower at the E1 shape (measured, T4) and 1.18 times at the E5 shape; the E2a shape was not measured, so I assume 1.12 to 1.18: **2.26 to 2.38 GPU-h, about 2.3**, about 1.2 hours of wall time on two GPUs. Approved by the user on 2026-12-14 up to **2.6 GPU-h**: no new run starts if the projection passes 2.6 GPU-h. The stop rule in c limits the loss if the fix does not hold: at most the first two runs, about 0.5 GPU-h. The job also runs a GradScaler check on the GPU first (a few seconds, REPORT.md section 8.6).

**g. Outcomes.** C1, the better-lr rule and C2 (E2a only, with the "necessary condition only" wording of Amendment 3b) are read from the new runs exactly as in Amendment 3 under rule a. The exploratory Mamba-against-transformer comparison on E2a uses the new Mamba and the old transformer runs, seed-paired.
**What this does not cover:** E2b stays deferred; E3 (all-fixed arm, needed for C2 itself), E4, E5, E6 are unchanged; the speed cost of the fix is accepted as measured; no other fp16 tensor was found near its limit but only the probed ones were searched (the headroom log in e extends the search for the repeat runs).


### Amendment 5 (2026-12-15, before the runs it covers; pilot approved by the user up to 0.3 GPU-h, to be launched only if both first runs of Job J pass the health rule): E5 learning-rate pilot

E5 (language-model parity, table above) has no learning rate or warmup fixed, and Amendment 1 item 5 requires a 10% check of its data path and step count before the full runs. This pilot does both: it is the 10% check and it selects the learning rate **before** any E5 result is seen.

**a. Pilot.** TinyStories BPE-4096 (private Kaggle dataset `krishangraju/tinystories-bpe4096-100m`), Mamba (d=256, 4 layers, `scan=kernel`, with the B14 fix) and the matched transformer (d=256, 4 layers, 4 heads, d_ff matched within 3%), L=512, batch 32, weight decay 0.1, betas (0.9, 0.95), clip 1.0, fp16 AMP, cosine to 10%; **610 steps (10% of 6,100) with a 30-step warmup**, learning rate in {3e-4, 1e-3, 3e-3}, **one seed (0)** for each model and lr, data seed = run seed so both models see the same windows. Every run logs the fp16 headroom every 100 steps and the health rule of Amendment 4a is applied to it (`kaggle/job_e5p.py`); the job also runs `scripts/gradscaler_nan_repro.py` on the T4 first (a few seconds). Validation: mean cross-entropy (nats/token) over 100 batches of random windows of the validation stream (1.6M tokens), the same windows for every run. 6 runs, `kaggle/job_e5p.py`, one T4, one after the other.

**b. Rule, fixed now.** Each model gets its own lr: the one with the lowest final validation loss among the runs that pass the health rule of Amendment 4a (non-finite parameters, or a loss scale below 1 at any logged point, or a stop by `train()` = failed; a failed lr is not eligible and is reported). If the best lr is 3e-4 or 3e-3 (the edge of the grid) the full E5 is **not** started and the result is reported as "optimum not bracketed"; a further amendment would extend the grid. If a model has no eligible lr, E5 is not started and the failure is reported. Ties (validation losses within 0.01 nats) go to the lower lr.
The full E5 (3 seeds, 6,100 steps, 300-step warmup, as in the table) then uses these two learning rates, and only after a further amendment states the lr, the warmup and the cost.

**c. What the pilot cannot say.** At 610 steps the best lr is probably higher than at 6,100 (short runs favour fast learning); one seed; a coarse grid (a factor of 3 or more); different warmup from the full run. So the pilot fixes a reasonable lr, not the best one, and the two models may be tuned unequally well. This is stated in the E5 report.

**d. Cost (estimate).** Measured step times (table above; Mamba times the 1.18 of the B14 fix at the E5 shape): Mamba 118 x 1.18 = 139 ms, transformer 88 ms. 610 steps: 85 s and 54 s per run; 3 lrs: 254 s + 161 s = 415 s = 0.115 GPU-h. Validation (100 batches, once per run) and start-up are not measured: allowance 0.1 GPU-h. **About 0.2 GPU-h (estimate); the user approved up to 0.3 GPU-h (2026-12-15).** For planning only: the full E5 would then cost 3 x (6,100 x 139 ms + 6,100 x 88 ms) = 69 min = **1.15 GPU-h** (estimate), plus evaluation.


### Amendment 6 (2026-12-15, before the runs it covers; approved by the user on 2026-12-15 up to 2.8 GPU-h): running E4 (MQAR-style task) with the B14 fix, the health rule, the headroom log and a budget cap

**This amendment changes how E4 is run. It does not change C6 or any other criterion** (C6 is as written in "What would count for and against each claim"; it says "Rule as C1, per n_pairs" and this amendment adds no reading of it). The E4 row of the table fixes the task, the pairs, the model sizes, the seeds and the step count, but not the learning rate, weight decay, batch or evaluation; these are fixed here, before any E4 run, for the runs only.

**a. Runs.** MQAR-style task (`mamba/data.py`, not a Zoology reproduction; see Amendment 3c): L=256, 32 keys and 32 values (vocabulary 65), pairs in {4, 8, 16, 32}, queries = pairs / 2, Mamba (d=64, 2 layers, `scan=kernel`, B14 fix) and the matched transformer (d_ff within 3%), seeds {0, 1, 2}, 30,000 steps, batch 64, **lr 1e-3** (the value of the learnability check, Job F; not tuned; the two models share it), weight decay 0.1 (not on A_log, D, norms, biases), betas (0.9, 0.95), warmup 100 then cosine to 10%, clip 1.0, fp16 AMP, headroom log every 500 steps. 4 x 2 x 3 = 24 runs. Data seed = model seed = run seed; the same sequences for both models of a seed. Final evaluation: 1,024 fresh sequences of the held-out split; **token accuracy over the query positions and sequence accuracy are both reported** (neither is declared "the" accuracy of C6 here).

**b. Reporting.** Per run: health (rule of Amendment 4a: non-finite parameters, or a loss scale below 1 at any logged point, or a stop by `train()`) and the fp16 headroom. Per pair count: both accuracies per seed for both models, and the seed-paired difference Mamba minus transformer with its 95% t-interval (df = 2) and the wording of C1's paired part ("not resolved (interval includes 0)", "first is larger", "first is smaller"). A cell (one model at one pair count) with a numerically failed seed is reported as "not assessable: numerical failure in k of 3 seeds", with the numbers it would have given. **No composite verdict for C6 is computed**: EXPERIMENTS.md does not define one, and any reading of the trend against C6 is made in the report, in words, from these numbers, with the ambiguity stated.

**c. Order, stop rule, budget.** Two lanes. The first two runs are Mamba with 32 pairs and Mamba with 16 pairs, seed 0 (the cells most likely to strain the model); if either is numerically failed, no further run is started and the failure is reported. Otherwise the other 22 runs follow seed by seed. No new run starts if the projected total passes **2.8 GPU-h** (the user's approval). `kaggle/job_k.py` (dry-run on the CPU in a fake mode and a tiny real run of `scripts/run_experiment.py e4`).

**d. Cost (estimate).** Measured step times at this shape (table above): Mamba 12.6 ms (times 1.116 for the fix, the ratio measured in Job J on the E1 and E2a shapes; not measured at this shape), transformer 9.9 ms. 30,000 steps: Mamba 423 s, transformer 297 s; with an allowance for evaluation and start-up (not measured) 450 s and 320 s per run: 12 x 450 + 12 x 320 = 9,240 s = **2.57 GPU-h**, wall time about 1.4 h on two GPUs. Worst case if Mamba fails at the gate: about 0.25 GPU-h (the first two runs).

**e. What this does not cover.** One lr for both models (Mamba and transformer may prefer different ones; a weak or null result may be a tuning effect); not a Zoology reproduction; no E3.

### Amendment 7 (2026-12-15, written BEFORE any all-fixed or E3 ablation run exists; scope approved by the user 2026-12-15: the all-fixed arm up to 1.2 GPU-h, then option A, which is not launched until the user confirms the Kaggle quota): E3, closing the gap in C2

**What this changes.** (1) **One rule is added to C2** (b below), written before any all-fixed result exists. The data that exist at this moment are the default arm only (Job J, E2a Mamba, sequence accuracy 1.000, 1.000, 1.000); no all-fixed model has been trained. (2) How E3 is run (b to d). C1, C3, C4, C5, C6, C7 are not touched. Options B to D of the cost table that was drafted before this version (Selective Copying at 20,000 or 40,000 steps for the other ablations; both tasks) are **not part of this amendment**.

**a. Measured step times (Job J: Mamba with the B14 fix, `scan=kernel`, one T4 per run, two runs in parallel; `results/e1_e2a_rerun_runs/*/summary.json`).** E1 shape (L=256, batch 64): 15.04 ms per training step (50,000 steps: 752 s of training, 9 s of evaluation by length; 761 s per run on average of 6 runs). E2a shape (Selective Copying L=512, batch 64): 29.34 ms per step (40,000 steps: 1,173.5 s per run, 3 runs). Ablated variants were **not timed**; the default's time is used for all of them. Note from Job K (E4): an estimate scaled from a table of step times measured at a different shape was 32% too low (Mamba 595 s per run against 450 s estimated), which is why the estimates here use measurements at the same shape and a 12% allowance in the caps.

**b. The all-fixed arm and the C2 rule.** Config: the E2a Mamba config of Amendment 3 and Job J (Selective Copying L=512, vocab 16, 16 tokens, 2 layers, d=64, batch 64, lr 1e-3, weight decay 0.1, warmup 100, cosine to 10%, 40,000 steps, fp16 AMP, B14 fix, headroom log every 500 steps) with `selective_delta=False, selective_B=False, selective_C=False` and everything else default (`scripts/run_experiment.py e2a --variant allfixed`), seeds {0, 1, 2}. The default arm is the three Job J E2a Mamba runs, reused (same code, seeds and data), paired by seed. Health rule of Amendment 4a applies to every run; a numerically failed run makes the all-fixed cell "not assessable: numerical failure in k of 3 seeds" with the numbers it gave, and C2 is not read.
**C2 is read as follows (this replaces the unspecified middle of the criterion in the C2 line; sequence accuracy on 1,024 evaluation sequences):**
- **For:** default Mamba at 0.9 or above in all 3 seeds (met in Job J) **and** all-fixed at 0.5 or below in all 3 seeds.
- **Against:** all-fixed at 0.9 or above in all 3 seeds.
- **Anything else is "not resolved":** any all-fixed seed between 0.5 and 0.9, or seeds split across the bands (for example one seed at 0.95 and two at 0.2).
Stop rule: seeds 0 and 1 run first, in parallel; if either is numerically failed seed 2 is not started. Cost: 3 x 1,173.5 s = **0.98 GPU-h** (estimate from the measured default time; the all-fixed model's own step time is not measured); cap **1.2 GPU-h** (approved); no new run starts if the projection passes it. `kaggle/job_e3.py`, part "arm" (job l).

**c. Option A: the ablation grid on induction heads (C3, C4, C5).** Task and model as in E1 (train L=256, vocab 16, 2 layers, d=64, batch 64, weight decay 0, warmup 100, cosine to 10%, fp16 AMP, B14 fix), **25,000 steps** as in the E3 row, **lr 1e-3** (the lr the Amendment 3 rule picked for Mamba in Job J; the two lrs were indistinguishable at L=256, so this is a convention, not a tuned value), seeds {0, 1, 2}, Mamba only. Ten variants (`scripts/run_experiment.py e3ih --variant ...`), each a change of the default `MambaConfig` and nothing else:
`default`; `nodelta` (selective_delta=False); `noB`; `noC`; `allfixed` (all three off); `noconv` (use_conv=False); `n1` (d_state=1); `n4` (d_state=4); `narrow` (dt_min=0.01, dt_max=0.02, log-uniform, instead of 1e-3 to 1e-1; **this definition of "delta range narrow" is mine, the E3 row does not give numbers, and nothing in the paper confirms it; fixed here before any run**); `zoh` (b_disc="zoh", exact B_bar of the paper's Eq. 4 instead of the official code's delta*B).
The default is re-run at 25,000 steps (E1 trained 50,000). 30 runs. Measurement: final sequence accuracy and token accuracy at L=256 on 1,024 evaluation sequences (no length sweep). Reading: C3 (delta, B, C each), C4 (conv) and C5 (zoh against euler) exactly as written in "What would count for and against each claim": paired by seed differences to the default with 95% t-intervals (df = 2), intervals containing 0 are "not resolved", C5's "no difference" needs an interval narrower than 0.05 as well; health rule per cell as above. d_state and narrow-delta have no criterion attached: reported as exploratory paired differences.
Order: the first two runs are the default and the all-fixed variant, seed 0 (parallel); if either is numerically failed nothing else starts; then seed by seed. Cost: 30 x 385 s (15.04 ms x 25,000 steps + 9 s) = **3.21 GPU-h** (estimate); cap **3.6 GPU-h**. `kaggle/job_e3.py`, part "grid" (job m). **It is not launched until the user replies "quota ok" with the remaining Kaggle GPU-hours** (the job refuses to start otherwise: `GRID_APPROVED = False` until set by hand).
Risk not costed: default Mamba reaches 1.000 on this task at 50,000 steps; at 25,000 steps it may or may not have (not measured at that length; the Job J curves in `metrics.jsonl` show when default reached 0.9 and can be read before the launch). An ablation that does not hurt cannot be told from the default at the ceiling, and with 3 seeds C5's "narrower than 0.05" may not be reachable; both would be reported as "not resolved".

**d. What this does not cover.** E3 on Selective Copying other than the all-fixed arm; other seeds; other tasks; ablated variants' step times; whether the choices above (lr, 25,000 steps, narrow range) are the best ones.

### Amendment 6b (2026-12-15; operational only: **no change to C6 or any criterion**; the user approved a total cap of 3.6 GPU-h for E4): relaunch of E4 after the first launch stopped on its budget rule

**What happened.** Job K ran its gate (Amendment 6c): Mamba with 32 pairs and Mamba with 16 pairs, seed 0, both **healthy** (minimum loss scale 32,768 and 16,384, parameters finite, no headroom flag; `runs/kaggle_k`), then stopped on its own budget rule: the measured 594.1 s and 588.1 s per Mamba run (30,000 steps) against the 450 s allowance of Amendment 6d (32% low) made the projection 12,236 s against the 2.8 GPU-h (10,080 s) cap. 1,191.8 GPU-s spent. 22 of the 24 runs were not started.
**Changes (run settings only).** (1) The cap is **3.6 GPU-h in total**, counting the 1,191.8 s already spent. (2) The two completed gate runs are **reused, not repeated**: the `mamba/` package, `train()`, the data code and the E4 config are byte-identical to the first launch (checked by diff of the payload `runs/kaggle_k/repo` against `main`; `scripts/run_experiment.py` has since gained a `--variant` option for E3 whose default changes nothing, covered by a test that the E1/E2a/E4 run names and configs are unchanged). (3) This session runs the other 22 runs (10 Mamba, 12 transformer) with the gate not repeated, under the same budget rule (cap 3.6 h minus the spent seconds = 11,768 s). A later numerical failure does not stop the job; it is reported per run and the cell is "not assessable" (Amendment 6, part b). Everything else in Amendment 6 stands, including the reporting without a composite C6 verdict.
**Cost (estimate).** Mamba 595 s per run (measured twice, 30,000 steps at lr 1e-3; the other pair counts have the same shape and are assumed equal). Transformer **400 s per run: not measured**, the table's 297 s scaled by the same factor 1.32 (an assumption). 10 x 595 + 12 x 400 = 10,750 s = 2.99 GPU-h, plus the 0.33 already spent: **3.3 GPU-h in total (estimate), cap 3.6.** If the transformer runs take more than 400 s the budget rule can stop the job before all 24 runs are done; the report then says which cells are missing.

### Amendment 8 (2026-12-15, before the runs it covers; approved by the user up to 0.3 GPU-h): extend the E5 learning-rate pilot to 1e-2 and 3e-2

**Why.** The Amendment 5 pilot (610 steps, 30-step warmup, seed 0, one T4; `runs/kaggle_e5p`) ended with all 6 runs healthy and, for both models, the best validation loss at **3e-3, the edge of the grid** (Mamba 3.2234, 2.6343, 2.3449; transformer 3.2265, 2.6350, 2.5062 at 3e-4, 1e-3, 3e-3). By Amendment 5b that is "optimum not bracketed": the full E5 is not started and the learning rates are not fixed. 5b says a further amendment extends the grid; this is it.
**a. Runs.** Learning rates **1e-2 and 3e-2**, both models, otherwise the pilot unchanged (Mamba d=256, 4 layers, `scan=kernel`, B14 fix; matched transformer; L=512, batch 32, weight decay 0.1, betas (0.9, 0.95), clip 1.0, fp16 AMP, cosine to 10%, **610 steps, 30-step warmup, seed 0**, the same 100 validation windows; headroom log every 100 steps; health rule of Amendment 4a). 4 runs, `kaggle/job_e5p.py` with `LRS_DEFAULT = "1e-2,3e-2"` (job e5q), one T4 after the other. The six pilot runs are reused (the same code: a diff of the pilot payload `runs/kaggle_e5p/repo` against the tree this job is built from shows every file of `mamba/` and `scripts/` identical except `scripts/analyze_e4.py` and `scripts/run_experiment.py`, which E5 does not use).
**b. Rule, as Amendment 5b on the union of the five learning rates {3e-4, 1e-3, 3e-3, 1e-2, 3e-2}.** Each model: the lr with the lowest final validation loss among the healthy runs; ties within 0.01 nats go to the lower lr; a failed lr is ineligible and reported; best at **3e-4 or 3e-2** (the edges) = "optimum not bracketed" again and E5 is not started. If both models are bracketed, a further amendment (drafted, not in force until committed) fixes each model's lr, the 300-step warmup and the cost of the full E5, before any E5 run.
**c. Caveat, stated in advance.** Short pilots tend to favour higher learning rates than full-length training does (610 steps against 6,100, a 30-step warmup against 300). **If the pick is 1e-2 or above, the full E5 at that rate relies on the health rule and the stop rule (loss scale below 1) to catch instability, and a run that stops or fails is reported as failed, not tuned away.** The pilot fixes a reasonable lr, not the best one; one seed; a grid with steps of a factor 3 and 3.3; the two models may be tuned unequally well.
**d. Cost (estimate).** Measured in the pilot: Mamba 90 s per run, transformer 58 s: 2 x 90 + 2 x 58 = 296 s. The first Mamba run of the pilot took 521 s (253 s at step 50 against 8.7 s in the later runs; cause not diagnosed, consistent with a one-time Triton compile at this shape); a new session may pay it again: allowance 430 s. About 730 s = **0.20 GPU-h; the user approved up to 0.3 GPU-h.** For planning, the full E5 (3 seeds, 6,100 steps, as the E5 row) would cost about 1.3 GPU-h (estimate from the pilot's step times: Mamba 134 ms, transformer 90 ms; plus 0.12 GPU-h first-use compile).


### Amendment 6c (2026-12-15; operational only: **no change to C6 or any criterion**; within the user's 3.6 GPU-h total cap for E4): second relaunch of E4 with measured transformer cost and a plain budget rule

**What happened.** The relaunch of Amendment 6b ran 2 transformer runs (32 and 16 pairs, seed 0; both healthy; **476.0 s each**, 952 s) and stopped on its budget rule: the transformer estimate of 6b (400 s, an assumption) was 16% low, and the rule that scaled all remaining estimates by actual / estimated projected 12,316 s against 11,768 s.
**Changes.** (1) Four runs are now reused: Mamba and transformer at 32 and 16 pairs, seed 0 (code and config identical; `runs/kaggle_k`, `runs/kaggle_k2`). (2) Both run costs are measured: Mamba 595 s (594.1, 588.1), transformer 476 s (2 x 476.0). Remaining 20 runs (10 + 10): 5,950 + 4,760 = 10,710 s. Spent so far 1,191.8 + 952.0 = 2,143.8 s. Total **12,853.8 s = 3.57 GPU-h (estimate) against the 3.6 GPU-h (12,960 s) cap: 106 s of slack (0.8%)**. (3) The budget rule is now plain: a run is not started if GPU seconds used + remaining time of the runs in progress + its own estimate exceeds the cap (12,960 - 2,143.8 = 10,816 s for this session). If the real runs cost a little more than measured, the last run or two (seed 2, 4 pairs) are not started and the report names the missing cells; the job never passes the cap. Everything else of Amendments 6 and 6b stands.

**Operational note (2026-12-15, after the amendment above was written; no change to C6 or any criterion): total cap for E4 raised from 3.6 to 3.9 GPU-h** at the user's instruction, so that a slow session cannot leave a cell with fewer than 3 seeds. The estimate is unchanged (12,853.8 s = 3.57 GPU-h); the cap is now 14,040 s, so the budget for this session is 14,040 - 2,143.8 = 11,896.2 s, which leaves 1,186 s (about 10%) of slack. The plain budget rule is unchanged. Approved by the user: up to 3.9 GPU-h in total for E4.


### Amendment 9 (2026-12-15, operational: **no change to any criterion**): caps carry a 10% margin, projections use 1.1 x the measured time

**Why.** The E4 total (Amendment 6c) came to 14,163.8 s against its 14,040 s cap (+0.9%): the budget rule projected with the measured per-run times and the real runs were 7% to 9% slower in that session. **Rule from now on, for every job launched under Amendments 10 and 11 and later:** (1) a job's cap is 1.1 x its estimate, the estimate being built from measured times (steady-state time per run plus an explicit allowance for first-use overhead); (2) the budget check projects with **1.1 x the measured time** of each run (GPU seconds used + 1.1 x the remaining time of runs in progress + 1.1 x the estimate of the run about to start, against the cap); (3) a job that cannot finish inside the cap skips its last runs and says which. Earlier amendments keep the caps they were written with. **Overnight limit given by the user (2026-12-15):** at most 2.0 GPU-h in total across all jobs of the night, each private, each capped as above.

### Amendment 10 (2026-12-15, written before any run of the full E5; decided overnight under the user's standing instruction that the full E5 runs only if the pilots bracket each model's optimum): the learning rates of the full E5, its cost and cap

**Pilot result, rule of Amendments 5b and 8b applied to the union of the five learning rates** (610 steps, 30-step warmup, seed 0, one T4, final validation loss in nats/token over the same 100 windows; every one of the 10 runs healthy by Amendment 4a; Jobs e5p and e5q; `scripts/pick_e5_lr.py`):

| lr | 3e-4 | 1e-3 | 3e-3 | 1e-2 | 3e-2 |
|---|---|---|---|---|---|
| Mamba | 3.2234 | 2.6343 | 2.3449 | **2.1946** | 2.6149 |
| transformer | 3.2265 | 2.6350 | **2.5062** | 3.5898 | 4.1976 |

Both models have an interior minimum (no tie within 0.01 nats): **Mamba 1e-2, transformer 3e-3. Both are bracketed, so the full E5 is started.** The two models get different learning rates because the rule gives each its own.
**Caveats (Amendment 8c applies in full).** (1) Mamba's pick is 1e-2, so the full run at that rate relies on the health rule and the stop rule (loss scale below 1) to catch instability; a run that stops or fails is reported failed, not tuned. (2) Short pilots favour higher rates than 6,100-step runs; the 30-step warmup is shorter than the 300-step warmup of the full run; one seed; the grid has steps of 3 to 3.3, so the pick is near the best, not the best. (3) At 3e-2 the fp32 gated product of Mamba reached 2.3e5 times the fp16 limit and the transformer's largest fp16 tensor reached 0.48 of it (just under the 0.5 flag); neither lr is used, but they say the margin above 1e-2 is thin. (4) The first Mamba run of each pilot session was slow (516.8 s in e5p, 197.5 s in e5q, against 88 s later: overhead 429 s and 109 s), cause not diagnosed. (5) The two models are tuned unequally well (one seed, 5 rates).
**Full run.** The E5 row of the table, unchanged: d=256, 4 layers, TinyStories BPE-4096 (100M tokens), L=512, batch 32, 6,100 steps, **300-step warmup**, cosine to 10%, weight decay 0.1, betas (0.9, 0.95), clip 1.0, fp16 AMP, B14 fix, seeds {0, 1, 2} with data seed = run seed (so both models see the same windows); Mamba `scan=kernel`; headroom log every 500 steps; health rule of Amendment 4a per run. Validation loss: mean cross-entropy over 300 batches of random windows of the validation stream (run_e5.py default), at step 6,100; a validation curve is also logged every 1,000 steps (run_e5.py defaults to 500; changed to save 0.1 GPU-h, no effect on the final number). **Reading: C7 exactly as written** (paired validation-loss difference by seed, 95% t-interval, df = 2; "parity" only if the interval lies within +-0.05 nats); a numerically failed run makes its seed "not assessable". `kaggle/job_e5.py`, two lanes (one T4 each), seed by seed.
**Cost (estimate, measured pilot times).** Mamba 136.15 ms per step (the step-610 wall time of the pilot runs without a slow start, 83.05 s / 610, startup included), transformer 83.2 ms (50.74 s / 610); one validation of 300 batches 12.9 s (Mamba) and 8.8 s (transformer) from the 100-batch pilot validations (4.3 s, 2.9 s); 7 validations per run (6 curve points + the final). Mamba 6,100 x 0.13615 + 7 x 12.9 + 1.5 = 922 s; transformer 6,100 x 0.0832 + 7 x 8.8 + 1.2 = 570 s; 3 seeds: 4,476 s; first-use overhead allowance 430 s (the largest seen); **4,906 s = 1.36 GPU-h (estimate); cap by Amendment 9: 5,397 s = 1.50 GPU-h.** If a lane pays the overhead twice or steps run slower, the last runs (seed 2) are skipped by the budget rule and named in the report.

### Amendment 11 (2026-12-15, **decided after seeing the ceiling in Job M** (Amendment 7 option A: default and 8 of 9 variants at sequence accuracy 1.000 in all seeds at L=256); exploratory; written before the evaluation runs): length evaluation of the Job M checkpoints

**Why and what it cannot do.** At L=256 the induction-heads task cannot tell the variants apart. The 30 checkpoints of Job M (all trained at L=256) are evaluated at L = 1024, 4096 and 16384 (E1's length protocol: at least 1,000 new sequences per length, the run's seed, Wilson intervals), to see whether the variants differ where the default is not at a ceiling. **This was decided after the L=256 results were seen. It cannot settle C3, C4 or C5**, which were read from the L=256 numbers under Amendment 7 and stay as read there; the numbers here are exploratory, any difference is reported as an observation with its intervals, and there is no pre-registered criterion for them. Also evaluated at L=256, as a check that each checkpoint loaded (new sequences, so equal to Job M's only up to sampling error). Eval only; no training; fp16 AMP as in training; the checkpoints are the output of the kernel `mamba-scratch-job-m`, attached as a kernel source. If no checkpoint is found on Kaggle the job does nothing and the result says "blocked".
**Cost (estimate).** Job J's E1 runs evaluated 7 lengths (256 to 16,384, 1,000+ sequences each) in 9.3 s per model (Mamba, `kernel`); these 4 lengths are about 70% of those tokens (tokens only; fixed costs per length ignored): 7 s per model (an estimate; the variants were not timed); 30 x 7 = 210 s + first-use overhead allowance 430 s = 640 s = 0.18 GPU-h; **cap by Amendment 9: 704 s = 0.20 GPU-h** (the user's limit: under 0.3). `kaggle/job_len.py`.

**Erratum to Amendment 11 (2026-12-17; the text above is unchanged).** The L=256 check did not use new sequences. The evaluation draws its batches with `induction_batch(task, bs, seed, "eval", i)`, the run's seed, the eval split and the batch index, so it uses the same sequences as Job M's own evaluation. The match is therefore exact, not "only up to sampling error": all 30 checkpoints reproduce the L=256 sequence accuracy in Job M's `summary.json` exactly (REPORT section 20). The check still shows that each checkpoint loaded; it says nothing about sampling variation at L=256.
