# Project log

## 2026-12-10: Phases 0 and 1

### Built
- Configs, seeding, run logger.
- Reference selective scan (sequential, exact ZOH optional), SelectiveSSM, Mamba block, MambaLM, recurrent `step()`.

### Decisions
- `ssm.py` added to the suggested layout. It owns the parameters; scan backends are pure functions with one
  signature, so Phase 2 and 3 backends slot in without touching checkpoints.
- Tensors are (batch, length, channel), as in the paper's Algorithm 2. The official code uses (b, d, l). Revisit for the kernel.
- Default `b_disc="euler"`, as in the official code. `"zoh"` is the paper's Eq. 4.
- Delta init is log-uniform, as in the official code. The paper's text says Uniform([0.001, 0.1]).
- The official code also clamps the initial delta at 1e-4. Left out: it would silently alter the delta-range ablation.
- RMSNorm. The paper's architecture section says LayerNorm (optional); its LM recipe and the official LM config use RMSNorm.
- `out_proj` is scaled by 1/sqrt(n_layer) at init and embeddings use std 0.02, as in the official LM.

### Results (CPU, PyTorch 2.15.0)
- 57 tests pass; `test_external_reference.py` is skipped unless `mamba_ssm` is importable.
- That file passes against state-spaces/mamba commit e9594ce. The scan and the whole block agree with the
  official ones in fp32, outputs and gradients. With identical weights the block outputs differ by about 3e-8
  relative and the worst parameter gradient by 3e-7. The official CUDA scan was replaced by the official CPU
  reference, so this does not test their GPU kernel.
- 20 bugs were planted one at a time and all 20 are caught. The first pass caught 18: the fp16 RMSNorm check was
  vacuous, and nothing covered the 1/sqrt(n_layer) scaling. Both tests were fixed; the model code was right.

### Timing of the reference scan (CPU, one run each; the machine has 8 logical cores and torch used 4 threads, d_model=64, 2 layers, batch 1, forward + backward)
| L | seconds |
|---|---|
| 256 | 0.17 |
| 1024 | 0.72 |
| 4096 | 4.98 |

### Open questions
- Triton on the T4: its README lists compute capability 8.0+ only, and the T4 is 7.5. Third parties do run Triton
  kernels on 7.5, so it may work. Needs a smoke test on Kaggle before Phase 3 is designed.
- The paper's Selective Copying run is L=4096, batch 64, 400K steps. Not yet costed on a T4; it probably needs shrinking.
- The paper gives 74K parameters for its 2-layer, D=64 induction-heads model. This repo and the official code both give
  66,496 at vocab 16, so the paper's run must have used a different setting. Which one is unknown.

### Next
- Phase 2: the fast PyTorch scan, tested against `ssm_ref.py`.

## 2026-12-10: Phase 2 (fast scan)

- `mamba/ssm_scan.py`, backend `"fast"`: chunked recursive-doubling forward, explicit backward with chunk recomputation.
- Matches the reference to 1e-10 (fp64) / 1e-5 (fp32) on outputs, final state and all seven gradients; 38 planted bugs, 0 survivors.
  Six further mutants were no-ops or equivalent (Python slice clamping, autograd casting gradient dtypes, autocast irrelevant
  without matmuls) and were discarded, not counted.
- Found by the first comparison: the ZOH series/direct switch in phi was inverted (fixed).
- Default chunk 64 = lowest median in a CPU sweep; 64 and 128 are not resolved from each other (256 and 8-32 are slower). Not known for the T4.
- Fresh-subagent review found: forward kept every state alive via views (fixed), double backward silently wrong (now blocked),
  an under-truncated phi series (fixed), weak fp16/dtype/non-contiguous tests (added), several over-precise claims (corrected).
- Backward computes all seven gradients even when some are not needed (autograd discards them). Cost not measured.
- Added `slow` and `gpu` pytest markers; `slow` tests are off by default.

## 2026-12-11: Stage 2 (T4 check, Job A)

- `kaggle/build_job.py` bundles `mamba/`, `tests/` into one private kernel script; `kaggle/job_a.py` is the entry.
- Job A ran once on a Kaggle T4 (2x T4 machine, capability 7.5, 64 KB opt-in shared memory per block, driver 580.178.04,
  torch 2.11.0+cu130, Triton 3.6.0, Python 3.13.16, nvcc 13.0 present): Triton vector add, a loop-carried recurrence h = a*h + b
  (fp32, and fp16 inputs with fp32 state) compile and match PyTorch (rel err 4e-8), a trivial `load_inline` CUDA extension builds,
  the repo's test suite passes there, and the PyTorch fast scan matches the reference on cuda.
- **Decision: Triton.** Not shown: that tl.associative_scan, atomics or the full backward work on sm_75 (not tried).

## 2026-12-11: Stage 3 (kernel), Stage 4 (experiment code), Stage 6 (SSD reference)

- Kernel route: Triton, backend `"kernel"` (`mamba/ssm_triton.py`); algorithm specified first on CPU in `mamba/ssm_lanes.py` (fp64, 18 planted bugs, 0 survivors).
- Kernel design choices: one program = one batch element x 16 channels, state tile in registers; per-program scratch for the recomputed
  chunk states (Triton has no indexable per-thread array); dB, dC via `atomic_add` (run-to-run variation in their last bits), dA, dD via per-program partials.
  Layout stays (b, l, d); transposes and a length-last layout were **not** measured.
- T4 results: see "T4 runs" below and `results/`.
- Stage 4: `mamba/baseline.py` (transformer), `mamba/data.py` (Selective Copying, Induction Heads, MQAR, byte-level text, optional BPE),
  `mamba/train.py`, `mamba/eval.py`, ablation switches in `MambaConfig` (selective delta/B/C, conv on/off; d_state, delta range, b_disc already existed),
  `scripts/stats.py`, `scripts/bench_generate.py`, `scripts/bench_train_step.py`, `scripts/smoke_cpu.py`. Task formats are our reading of the papers; details
  that the papers do not fix are marked "unconfirmed" in `data.py`. CPU smoke runs only show the pipeline works.
- Stage 6: `mamba/ssd_ref.py`, recurrent / quadratic / chunked forms of the Mamba-2 layer, tested equal in fp64, 16 planted bugs, 0 survivors. Reference only.
- Fixed non-selective B = 1 and C ~ N(0, 1/n) at init for the ablation switches: our choice, not the paper's.
- The `pip install` of a Triton CPU interpreter into `.venv` was refused by the sandbox, so the kernel was never run before the T4.

### T4 runs (Kaggle, private kernels, one Tesla T4 each; Triton 3.6.0, torch 2.11.0+cu130)
| job | what | result |
|---|---|---|
| A | environment; Triton and CUDA-extension smoke; fast scan on cuda | all ok; Triton works on sm_75 |
| B (twice) | kernel tests + scan benchmark; the second run on commit 8be89e2 | 153 passed, 1 skipped both times; kernel 24-28x faster than the PyTorch scan at L >= 1024 (b=2, d=512, n=16); 12-28x over both sessions |
| C | 32 planted kernel bugs | 28 caught, 4 survived (2 barrier removals: not detectable; unmasked atomic: adds zeros; dh0 dtype: autograd re-casts) |
| D | full suite, AMP smoke training, throughput, generation | suite: only a too-tight golden test failed (fixed, see below); training path ran; throughput and generation tables in REPORT section 5 |
| E | throughput for the remaining presets | in REPORT section 5 and `notes/EXPERIMENT_PLAN.md` (not committed) |
- Smoke-run diagnosis: the GPU selective-copy run where Mamba stayed at chance is reproduced step for step on CPU in fp32 (loss to 4 digits), so fp16 AMP is not the cause; Mamba learns with more steps
  (L=64, 1000 steps: accuracy 0.31) or a shorter sequence (L=24, 300 steps: 0.37). Details in REPORT section 5, `results/cpu_diagnosis_selective_copy_smoke.json`.
- The BPE round-trip test failed on the first Kaggle run (no byte-level decoder), a bug predicted by review; fixed, passes on Kaggle in Job D.
- A golden-value test I wrote (sum of all parameters at seed 5, 1e-9) failed on Kaggle: torch builds differ in the last bits (my first fix, a golden sum over only the
  uniformly drawn weights at 1e-9, failed there too, at the 7th digit). Replaced by an in-process replay of the original draw order with exact equality; no tolerance was loosened.
- GPU use: scripts ran 28.2 min in total over 7 jobs (sum of the scripts' own timers); with session start-up this is at most about 45 min (estimate), against the 2 h limit.
- Planted-bug totals: scan 38 (0 survivors), lane spec 18 (0), kernel 32 (4 survivors, classified), Stage 4 code 31 (0, 2 equivalent mutants discarded), SSD 16 (0).
- Stage 5: costed plan in `notes/EXPERIMENT_PLAN.md` (git-ignored, as CLAUDE.md requires for notes/). Nothing in it has been run as an experiment.
- `EXPERIMENTS.md` (committed 2026-12-11): the run table E1-E6 and the pass/fail criteria for claims C1-C8, fixed before any run; later changes only as dated amendments.
- Learnability check (Job F, 2026-12-11, `results/t4_learnability_check_job_f.json`): one seed, 10% of planned steps. Mamba solves induction heads (L=256) by step 3000; the matched transformer stays at chance
  (5000 steps); Mamba on selective copy is slow at L=512 and flat at chance at L=4096 (2000 steps); both leave chance on MQAR. Consequences are recorded as Amendment 1 in `EXPERIMENTS.md`.
- Amendment 2 runs (2026-12-11, Jobs G and H, `results/t4_amend2_*.json`): transformer on induction heads at batch 8 stayed at chance for 50K steps at both lr (0.073 and 0.071; chance 0.067), so by the rule
  the batch-64 fallback ran (seed 1, lr 2e-4, 50K steps, 0.14 GPU-h estimated): solved, token accuracy 1.000, transition between 7.5K and 10K steps. E1's transformer runs therefore use batch 64 (Amendment 2b), and the table must say so.
  E2b pilot (Mamba, L=4096, 20K steps): token accuracy 0.247 > 0.10, so the rule lets the six E2b runs go ahead; they cost about 2.3 GPU-h (over 2 h) and are NOT started, waiting for approval.
- E5 data path (CPU): TinyStories slice -> BPE 4096 -> streams -> 20 steps of both models worked unchanged (`scripts/lm_pipeline.py`, `results/cpu_lm_pipeline_check.json`); new `encode_stream`, `lm_batch` with tests and 8 planted bugs (0 survivors). 221 tokens per story, so
  100M tokens is about 450,000 stories. Kaggle kernels are built with internet off, so the full slice needs a decision on how to get the data there.
- Task formats checked against the Mamba and Zoology papers: REPORT section 6. The paper's induction-heads steps are 204,800 (Mamba), not 50K; attention models did not learn at lr 1e-3 in the paper either.
- E5 data set (2026-12-11, `scripts/prepare_tinystories.py`): TinyStories (licence cdla-sharing-1.0 per the dataset card) re-tokenised with a byte-level BPE of 4096 trained on 470,000 train stories only:
  train stream 100,000,157 tokens (434,843 stories, 391.6 MB of text, 3.916 bytes/token), validation stream 4,884,011 tokens (the whole validation split, 21,990 stories), uint16, `<eos>` after every story.
  Uploaded as the PRIVATE Kaggle dataset `krishangraju/tinystories-bpe4096-100m` (191 MB; the README and SHA-256 sums of all three data files are in it and in `counts.json`).
  `scripts/run_e5.py` and `kaggle/job_e5.py` read it with internet off; CPU dry run on the real files passed. The E5 job refuses to start until an amendment fixes the learning rate (EXPERIMENTS.md E5 does not give one). Not run on a GPU.
- E1 and E2a results (Job I, 18 runs, 3.70 GPU-h by script timers, `results/e1_e2a_*`, REPORT section 7). **6 of the 9 Mamba runs failed numerically** (rule in `scripts/run_health.py`: non-finite parameters, or fp16 loss scale below 1 at any logged point): E1 lr 2e-4 s2 and lr 1e-3 s1, s2 ended with NaN weights; E2a s0 and s2 had the loss scale collapse to 9.3e-10 and 2.2e-16 (updates underflow); E1 lr 2e-4 s0 is flagged by the scale rule (scale 1.2e-7 at the end) although it learned. No transformer run failed. Literal criterion outputs: C1 **against** (Mamba 0.957, 0.780, 0.078 at L=4096; paired difference +0.542 +- 1.149, not resolved), C2 **not resolved** (E2a Mamba 0.000, 1.000, 0.000; transformer 0.993, 0.971, 0.982). **These runs do not test C1 or C2**, because the failed runs measure the failure. The cause is under diagnosis (bug B14). The repeat runs need a fix and a new amendment first.
- Bug B14 (2026-12-11, REPORT section 8, `results/b14/`): the fp16 failure of the Mamba runs is, at least for E1, an overflow of the gated product `y * silu(z)` in the second block: one element of one batch was 66,818 in fp32, above fp16's 65,504; it became inf, made the whole token and the loss NaN and every gradient non-finite. Reproduced on a T4 (instrumented re-run, first skipped step 5,165); the saved weights and batch overflow identically with the PyTorch scan on CPU, so it is the model's arithmetic, not the kernel. Fix: `out_proj(y * silu(z))` and the scan output in fp32 (`MambaMixer._gated_out`); six tests fail before and pass after; Mamba training steps are 12% (E1 shape) to 18% (E5 shape) slower. **Not established:** how the weights became NaN after the overflow began (not observed), and whether the E2a failures have the same cause (the trend of the gated product is consistent with it; an overflow was not observed in 6,030 steps). GPU time 0.43 GPU-h. Amendment 4 (repeat of the 9 Mamba runs, about 2.3 GPU-h, estimate) is drafted and not committed.
- B14 follow-up (2026-12-15, REPORT 8.6, `results/b14/skip_scale_sweep.json`): why the weights went NaN although GradScaler skips non-finite steps. Measured on the CPU: at a loss scale <= 1e-40 `GradScaler` reports found_inf = 0 and the unscaled gradients are NaN (zero scaled gradients times 1/scale = inf), the optimizer steps and writes NaN into all weights; at >= 1e-38 it does not. The three NaN-weight runs of Job I are the three with a minimum loss scale of exactly 0. `train.py` now stops with finite weights when the scale is below 1 (tests that fail on the old loop); a headroom probe logs the largest |activation| as a fraction of 65,504 every 500 steps and `run_health.py` flags fp16 tensors above 0.5. Not shown: the CUDA behaviour (checked in Job J) and a natural replay of the streak (started, stopped without output). Amendment 4 is in force (approved 2026-12-14).
- Job J (2026-12-15, Amendment 4, REPORT section 9, `results/e1_e2a_rerun_*`, `results/t4_job_j_rerun.json`): the 9 Mamba runs repeated with the B14 fix and the new `train()`: **0 of 9 numerically failed** (Job I: 6 of 9), the stop rule never fired, lowest loss scale 64, no fp16 headroom flag (largest fp16 tensor 0.067 of 65,504). The fp32 gated product reached 1.55 x the fp16 limit in one run (E1 lr 1e-3 s2) and 0.68 in another. Literal criteria, all runs healthy: **C1 against** (Mamba at lr 1e-3, L=4096: 0.473, 0.935, 0.793; paired difference to the transformer +0.671 +- 0.607), **C2: necessary condition met** (1.000 in 3 of 3), C2 itself not assessed (needs E3). The CUDA `GradScaler` shows the same NaN behaviour as the CPU (scale <= 1e-40). GPU time 2.25 GPU-h (script timers; estimate 2.3, cap 2.6). Awaiting the user's review; not pushed.
- 2026-12-17: the user read the overnight E5 and length-evaluation results; merged. Erratum below Amendment 11 (the L=256 check reused Job M's sequences, so the match is exact). Amendments 12 (symmetric E5 lr refinement), 13 (MQAR diagnostic pilot, not a test of C6) and 14 (pre-registered C9: default against no-delta at L=4096, seeds 3 to 7; all-fixed arm dropped on cost; named C9 because C8 is E6) committed and pushed before their runs. README and REPORT state C7 with its conditions (one dataset, one size, pilot-picked rates) and the length evaluation as a hypothesis with C9 pending. `make_all_tables` now also covers `e5_pilot_pick.json`.
- 2026-12-17 GPU results (local branch gpu-results-1217, pushed only after the user reads them): A12 (job e5r, 0.12 GPU-h): neither E5 pick changes, C7 stands (transformer 2e-3 missed the tie rule by 0.0003 nats). A13 (job n, 0.38 GPU-h): no run of either model left the MQAR plateau at 3e-4 to 3e-3 (best transformer 0.052 at 4 pairs): report and stop. A14 (job o, 1.08 GPU-h): **C9 "for"**, default minus no-delta at L=4096 +0.474 +- 0.414 (lower end +0.060), seeds 3 to 7, all healthy. REPORT 21 to 23.
- 2026-12-18 (pushed): README results-by-claim summary, REPORT abstract and limitations, E4 closed as future work; fresh clone of origin passed (361 passed, 155 skipped; tables 15/15), tag v1.0 on 4d4d08d. GitHub Actions CPU workflow and badge (first run failed on tokenizers 1.0.0; pinned 0.23.3). Zoology-format MQAR task; CPU check, transformer only: both formats learned at L=64 (2/2 seeds), at L=256 Zoology 1.000 and ours 0.356 (1 seed), an E4 redo is drafted, not approved. Mamba-2 chunked SSD (`mamba/ssd.py`, fp64/fp32 values and gradients, 10/10 planted bugs). CPU demo notebook with a test. Amendments 15 and 16 and note 16e pushed before their runs.
- 2026-12-18 GPU results (read by the user and pushed 2026-12-18; every result before A16 used the old kernel launch rule, BD 16 and 1 warp: kaggle/README.md): A15 (job q, 1.90 GPU-h, exploratory): E1 Mamba at 150,000 steps, 3 healthy runs, L=4096 seq acc 0.612 / 1.000 / 0.419: not every seed reaches 0.9 (REPORT section 24); C1 unchanged. A16 (job p, 0.10 GPU-h): kernel default BD 64, 4 warps at n=16, 21% / 11% faster scan at the E1 / E5 shapes on one T4; kernel test file 154 passed 1 skipped after a rerun with both GPUs visible (note 16e, bug B17 in the job); REPORT section 25.
- 2026-12-19 GPU results (local branch gpu-results-1219, not pushed until the user reads them): A17 (job r, 2.03 GPU-h, 1.7% over the 2.0 cap because started runs ran long): E4 in the Zoology format, 10 of 12 runs (budget rule stopped seed 2 at 4 pairs), all healthy. 4 pairs: Mamba 0.999 / 0.995, transformer 1.000 / 1.000, C6 rule **not assessable: only 2 paired seeds ran**. 16 pairs: both 0.000 in 3 of 3, **not assessable: both models failed**. First evidence our Mamba learns MQAR (4 pairs, this format); no C6 reading. REPORT section 26.
- 2026-12-19: the user read job r's results; merged and pushed. Amendment 18 (budget rule: runs in progress count max(1.5 x estimate, elapsed); Amendment 9's left out elapsed time) pushed before job s. Job s (0.34 GPU-h, cap 0.5): the 2 skipped runs, healthy; Mamba 0.990, transformer 1.000. **C6 at 4 pairs: not resolved** (-0.005 +- 0.011, every Mamba seed >= 0.9); 16 pairs not assessable. Local branch gpu-results-1219b (on v11-docs), not pushed.
- 2026-12-19: traceability before v1.1: generated tables for the all-fixed token accuracies (`e3_allfixed_analysis.json`) and the cost percentages (`costs_analysis.json`: A16 kernel speedups, B14 slowdown, Job K's cap overshoot, no-delta parameter count); `scripts/check_readme_numbers.py` and a test: every decimal and percentage in README is in a regenerated table (non-results listed with reasons). 10/10 planted bugs caught; tables 20/20.
- 2026-12-25 (read by the user, pushed): A19 (job a19, Kaggle 2 x T4, 2.28 GPU-h by script timers, about 1.72 h of quota by session wall-clock; exploratory, not a test of C6): at 16 pairs, 3x the steps, the transformer learns only at 3e-3 (sequence accuracy 1.000; 3e-4 and 1e-3: 0.000); one Mamba run at 3e-3 reaches 0.985 (seed 0). All 4 runs healthy. A20 via A21b (jobs abl0, abl1, Kaggle CPU, no GPU quota; exploratory): of the three MQAR format differences only power-law query positions decide learnability (sufficient and necessary in both seeds). REPORT sections 27, 28; tables regenerated by make_all_tables (24 files). Bug B21 (the A19 driver recorded triton None: import path) fixed with tests. C6 stays "no reading".
- 2026-12-25: Mamba-2 SSD Triton kernel (REPORT section 29), forward and backward, tiled to 32 x 32 for the T4's shared memory (B20). On one Kaggle T4: run 2 passed 37 of 38 GPU tests under the pre-set rule; the failure (dA 1.25e-10 where it is structurally 0, at l = 1 without h0) was a leak, bug B22: the diagonal term exp(S_t - S_t), which has no gradient, entered dS as +v and -v in separately rounded partials. Fixed by masking it out of dS before accumulation; a CPU test of the exact zero fails on the old mirror. Run 4 (after the fix): 38 of 38 GPU tests, 49 of 49 planted kernel bugs caught by passing tests; mirror bugs 23 of 23. Benchmark over three runs: faster than the PyTorch chunked form at d_state 16 (3.2 to 5.2x forward, 1.5 to 3.0x forward and backward), slower at d_state 64 for long sequences. Tables regenerated by make_all_tables. No model trained with SSD.
- 2026-12-25: Amendment 22 (job a22, REPORT section 30): C6 at 16 pairs, Zoology format, lr 3e-3, 90,000 steps, fresh seeds 1-3, all 6 runs healthy. Rule 17c label "against" (Mamba seed 2 at 0.000); paired difference +0.324 +- 2.848, not resolved. Bimodal runs; Mamba learned 2/3 (late), transformer 1/3; the seed dominates; no overall C6 verdict. 64 pairs not run (budget rule). 1.83 h of Kaggle charge.
- 2026-12-25 and 26: Amendment 23 (jobs a23s1, a23s2; REPORT section 31; n = 11 per model fixed in 6c6c3cb before any run): at 16 pairs, lr 3e-3, all 22 runs healthy; Mamba learned 7 of 11, the transformer 1 of 11, Fisher two-sided p = 0.0237: resolved under these settings, not a C6 verdict (the rate was picked on one transformer pilot and seems poor for the transformer). Probe pa23: packing 3 runs per T4 (+23% runs per hour); runs are not deterministic (loss differs by up to 0.075 / 0.143 in 1,000 steps). Amendment 24 (job ssdt, section 32): no SSD tile setting faster in every cell, default kept. Amendment 25 (CPU, section 33): format gap in 6 of 8 seeds; seeds 4 and 7 are exceptions. Read by the user on 2026-12-27 and pushed.
- 2026-12-27 (closing session): B26 fixed (suite job counts from pytest's JUnit report; at -qq pytest prints no count line; 4 tests, 3 fail on the old parser; the release suite includes the one slow test). A23 planted bugs rerun in full on Kaggle CPU (job plant23): 27 of 27 non-equivalent mutants caught (2 by a hang), the 1 equivalent mutant survived. Hygiene: no checkpoint, data or credential file and no blob over 1 MB in pushed history; two checkpoints removed from the history of an unpushed local branch only. MIT licence; CLAUDE.md marks the project closed at v1.2.
