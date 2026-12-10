# Work plan: Phase 2 onwards

Work through the stages in order. A stage is done when its "Done when" list holds and the evidence (test output,
planted-bug count, timings) has been shown. If a stage is blocked by something only Krishang can provide, finish all of
it that does not need him, record the blocker, and go on.

## Limits for unattended work

- GPU: at most 2 hours of Kaggle GPU session time in total across all jobs in one night. Smoke tests, correctness tests
  and short benchmarks only. No training sweeps. Keep a running tally in `notes/INTERNAL_LOG.md`.
- Kaggle only if the `kaggle` CLI is already installed and authenticated. Check with a harmless list command. If it is
  not, build the job folders, leave them ready to push, and say so in the report. Do not try to set up credentials.
- Kaggle kernels are private. Each has a time limit inside the script as well as `--timeout` on push.
- No pushes to GitHub, no merges to `main`, no Hugging Face uploads, no publishing. Krishang reviews first.
- Installs go into `.venv` only, from PyPI or the PyTorch index. Change nothing else on the laptop.
- Keep CPU tests under about 60 seconds in total. Mark slower ones `slow` and leave them out of the default run.

## Stage 0: baseline (10 minutes)

Create branch `phase-2-onwards`. Add `notes/` to `.gitignore`. Run the tests and record the result. Record Python and
PyTorch versions, CPU, RAM, and whether a CUDA GPU or a C++ compiler is present.

## Stage 1: fast scan in PyTorch (Phase 2)

New file `mamba/ssm_scan.py`, registered in `SCANS` as `"fast"`.

### Maths

Write each state component as h_t = a_t h_{t-1} + b_t, with a_t = exp(delta_t A) and b_t = B_bar_t x_t. The pair
composition (a2, b2) o (a1, b1) = (a2 a1, a2 b1 + b2) is associative, so prefixes can be combined in log2(L) rounds
of recursive doubling.

Do not use the closed form h_t = exp(S_t) * sum_s exp(-S_s) b_s with S = cumsum(delta A). exp(-S_s) overflows fp32 once
|S| > 88: at A=-16, delta=0.1 that takes 56 steps. Doubling only multiplies numbers in (0, 1], so products can underflow
to zero, which is the right answer, and never overflow. This is the "work in log space" question from the brief: keep
exponents as sums when forming products of A_bar if useful, but never divide by them.

Backward, for loss gradients gy (b, l, d) on y and gh on the final state. Define lam_t = dLoss/dh_t in total:

    lam_t = gy_t C_t + a_{t+1} lam_{t+1}          with lam_L = gy_L C_L + gh

This is the same recurrence run backwards in time, so the forward primitive is reused on flipped tensors. Then, with
h' = h_{t-1}, z = delta A, and g = delta (euler) or expm1(z)/A (zoh):

    dx     = sum_n lam g B  +  D gy
    ddelta = sum_n lam (A a h' + g' B x)          g' = 1 (euler), a (zoh)
    dA     = sum_{b,t} lam (delta a h' + p B x)   p = 0 (euler), delta^2 phi(z) (zoh)
    dB     = sum_d lam g x        dC = sum_d gy h        dD = sum_{b,t} gy x        dh0 = a_1 lam_1
    phi(z) = (z e^z - expm1(z)) / z^2 = 1/2 + z/3 + z^2/8 + z^3/30 + z^4/144 + ...

The direct form of phi cancels badly near 0. With those five terms, switching to the series below |z| = 0.2 kept the
fp32 error under 1e-6 in a check.

These equations were checked in fp64 with `gradcheck` for both discretisations and against autograd through the
reference (fp32 agreement around 1e-6). A disagreement therefore points to the implementation.

### Memory

Storing every h costs b*l*d*n*4 bytes: 1.07 GB for one layer at b=8, l=4096, d=512, n=16. So split time into chunks of
K steps and keep only the state at each chunk boundary (17 MB at K=64). Backward visits chunks last to first,
recomputes that chunk's states from its boundary, and passes dh0 of one chunk to the previous one as its gh. This was
also checked against the reference. It is the idea behind the paper's recomputation, and the GPU kernel will use it.
Do not recover h_{t-1} by inverting the recurrence: dividing by a small a_t amplifies rounding error.

### Build

- `torch.autograd.Function` with the explicit backward above, `chunk` as a parameter, both discretisations, h0 and h_last.
- Handle L not divisible by K, L < K, L = 1, inputs that do not need gradients, fp16 inputs, and autocast.
- Set the default chunk size from a measurement, and record it.

### Tests (`tests/test_ssm_scan.py`, shared with later backends through a parametrised fixture)

- Outputs, final state and all seven gradients against the reference, over random shapes and both discretisations:
  fp64 to 1e-10 relative, fp32 to 1e-5 relative (norm-wise).
- `gradcheck` in fp64. Chunk size does not change results. Split sequences with a carried state match the whole.
- Stress: very small and very large delta, n=1, L up to 8192. Compare with the reference run in fp64.
- `MambaLM` with `scan="fast"` matches `scan="ref"` for logits and parameter gradients; `step()` still matches.
- Memory: the saved tensors must not grow as l*d*n. Check with `torch.autograd.graph.saved_tensors_hooks` or by
  inspecting `ctx`, not by eye.

Done when: tests pass, planted bugs are caught, a CPU timing table against the reference is saved, and REPORT.md has a
section on the scan, its stability and its memory.

## Stage 2: prove the kernel route on the T4 (start of Phase 3)

- `kaggle/` job builder: bundles `mamba/`, `tests/` and one entry script into a private kernel, since a push uploads a
  single code file. It prints the cmd.exe commands to push, poll and download. T4 x2 is `--accelerator NvidiaTeslaT4`.
- Job A, about 10 minutes of GPU: record GPU, driver, CUDA, PyTorch and Triton versions; run the test suite on cuda;
  compile and run three small Triton kernels on the T4 (vector add; a loop-carried recurrence h = a*h + b over time in
  fp32; the same with fp16 inputs). Check values against PyTorch. Also check that `nvcc` exists and that a trivial
  `torch.utils.cpp_extension` CUDA module builds.
- Decide Triton or CUDA from the result and log the decision with the evidence. Triton is preferred if it works.

If Kaggle is not available tonight, leave Job A ready and write Stage 3 so that the decision stays open.

## Stage 3: the kernel (Phase 3)

### Design to start from

- One lane is a (batch, channel) pair with its n states. Lanes are independent; a block handles a group of lanes and
  steps through time with the states in registers. A, B_bar and the product with C are formed inside the kernel, so
  nothing of size l*d*n ever reaches global memory. That fusion is the point of the kernel.
- Forward writes y, the final state, and the states at chunk boundaries.
- Backward walks chunks in reverse: recompute the chunk's states into local memory, then run lam backwards,
  accumulating gradients. At n=16, fp32 and K=64 that is 4 KB a lane; shared memory on this GPU is 64 KB a block.
- dB and dC sum over channels, and dA and dD sum over batch and time, so lanes write to shared outputs. Pick atomics, or
  per-lane partial sums reduced afterwards, and say why. Atomics make the result vary slightly from run to run.
- Inputs may be fp16. State, delta, A_bar and all accumulators are fp32.
- Memory layout is (b, l, d) today. Length-last may be faster. Measure the transposes as part of the total time.

### Order of work

1. Write the per-lane forward and backward as plain loops in Python on CPU and check them in fp64 against the reference.
   This is the kernel's specification.
2. Port to the chosen route, forward first, then backward. Register it as a backend with a clear error when no GPU exists.
3. Run the shared backend tests on the T4: fp32 to 1e-5; fp16 inputs with an fp32 state to 1e-3, against the reference
   given the same rounded inputs. Include n in {1, 4, 16, 64} and lengths that are not multiples of the chunk.
4. `scripts/bench_scan.py`: forward+backward time and peak memory for reference, fast and kernel, L from 256 to 16384.
   Warm up, call `torch.cuda.synchronize()`, take medians over repeats with spread, reset peak memory for each case, and
   record out-of-memory as a result. Plot log-log with units, plus a table.

Done when: correctness passes on a real T4 and the benchmark ran there. Otherwise the stage is "written, not validated on
GPU", and is described that way everywhere.

## Stage 4: experiment code (Phase 4, CPU-tested, not run at scale)

- `mamba/baseline.py`: pre-norm causal transformer with RMSNorm, RoPE, SwiGLU, tied head, scaled-dot-product attention,
  and a KV cache for generation. Test causality, cached against full forward, and parameter counts. A helper picks
  configs whose counts match Mamba's within 3%.
- `mamba/data.py`: Selective Copying, Induction Heads, MQAR, char-level text, TinyStories with a small BPE tokenizer.
  Read the source papers for exact task formats and mark anything unconfirmed. Test each generator with a hand-written
  solver that must score 100%, check that targets cannot be read off trivially, and keep train and eval seeds disjoint.
- `mamba/train.py`, `mamba/eval.py`: fp16 AMP with `GradScaler` and fp32 master weights, clipping, warmup plus cosine,
  no weight decay on A_log, D, norms and biases, one seed per GPU, and checkpoints that restore the model, optimiser,
  scaler, RNG and step. Test that stop-and-resume equals an uninterrupted run. Hugging Face upload is optional, reads its
  token from the environment, and is off by default.
- Ablation switches: selective or fixed delta, B and C; state size; convolution on or off; delta init range; b_disc.
  Test that each switch changes exactly what it claims to.
- `scripts/stats.py`: mean and 95% t-interval over seeds, and paired differences by seed. With three seeds the t factor
  is 4.30, so intervals are wide. Say so instead of hiding it.
- Generation benchmark: latency per token and state memory against length, recurrent Mamba against the KV cache.
- Smoke runs on CPU: both models learn a tiny version of each synthetic task. Log them through `RunLogger`. These show
  that the pipeline works. They are not results.

## Stage 5: cost the real experiments

Write `notes/EXPERIMENT_PLAN.md`: each run with its question, config, seeds, steps, estimated T4 hours and expected file
outputs, in priority order, fitted to 30 GPU-hours a week. Base estimates on measured T4 throughput if Job A or the
benchmark gave any; otherwise mark them as guesses and list the short timing job that would replace them. Scale down
Selective Copying honestly and name each change from the paper. State before running what result would count for and
against each claim.

## Stage 6: if time remains

Phase 5, reference only: the SSD layer of Mamba-2 (Dao & Gu 2024, arXiv 2405.21060). Derive the quadratic, recurrent
and chunked forms, implement all three on CPU, and test that they agree. No performance claims.

## Stage 7: hand over (always do this, and leave time for it)

- Full test run, planted-bug totals, clean `git status`, everything committed on the branch.
- README status table and REPORT.md updated with measured facts only.
- `notes/MORNING_REPORT.md`, one to two pages:
  1. What was finished, with evidence. What is written but not validated. What was not started.
  2. Decisions that need Krishang, each with a recommendation and its cost in GPU-hours.
  3. cmd.exe commands to review the branch, run the tests and launch the next jobs.
  4. Bugs found, weak spots, and anything that might be wrong.
  5. GPU time used.
  6. Ten questions a professor could ask about the new code, with short answers and file references. Krishang has to be
     able to derive and defend all of it, so explain the scan adjoint and the recomputation scheme properly.
