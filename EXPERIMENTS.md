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

(none yet)
