# mamba_scratch: working rules

Mamba (Gu & Dao 2023, arXiv 2312.00752) built from scratch in PyTorch by Krishang, for research internship
applications. A professor will read this repo. Correctness, clear evidence and modest claims matter more than scale
or speed of delivery. The detailed work plan is in `PLAN.md`. Read it at the start of a session and after compaction.

Krishang knows PyTorch internals, autograd, CUDA basics and training loops. Explain SSM-specific maths; skip basics.

## Where things stand

Phases 0 to 6 are on `main` (pushed). 337 CPU tests pass, 155 skipped (154 need a GPU and Triton, 1 needs `mamba_ssm`) on the
laptop (2026-12-15, end of the overnight run). On a Kaggle T4 the kernel tests passed (Triton 3.6.0, torch 2.11, one machine; nothing is known about other GPUs or Triton versions).
Experiments run so far: E1 and E2a (Job I, 18 runs, 3.70 GPU-h; REPORT.md section 7). **6 of the 9 Mamba runs failed numerically in fp16**
(NaN weights, or a collapsed loss scale), so the literal outputs (C1 "against", C2 "not resolved") are not tests of the claims. No transformer run failed.
Bug B14: the fp16 product `y * silu(z)` overflowed in one run (found by an instrumented re-run); fixed by keeping it and `out_proj` in fp32
(`MambaMixer._gated_out`, Mamba steps 12% to 18% slower). Bug B15: `GradScaler` writes NaN into the weights when the loss scale is about 1e-40 or less
(measured on the CPU, not yet on CUDA), which is how three Job I runs ended; `train()` now stops with finite weights when the scale is below 1.
`train()` also logs a read-only fp16 headroom record every 500 steps. Job J (EXPERIMENTS.md Amendment 4, 2.25 GPU-h) repeated the 9 Mamba runs with the fixes: **0 of 9 failed numerically** (REPORT section 9); C1 "against" (Mamba L=4096 at lr 1e-3: 0.473 / 0.935 / 0.793; paired difference to the transformer +0.671 +- 0.607), C2 necessary condition met (C2 itself needs E3). The CUDA `GradScaler` shows the same NaN behaviour as the CPU. E2b is deferred and E6 was not run beyond the one measurement. E3 (C2 "for" on Selective Copying; the induction-heads ablation grid is at the ceiling, so C3 to C5 are not resolved) and E4 (all 24 runs healthy, but neither model learned the task: no C6 reading) are in REPORT sections 10 to 12; the claim-by-claim table is REPORT section 15. The full E5 and an exploratory length evaluation of the E3 checkpoints ran overnight on 2026-12-15 (Amendments 9 to 11); their results are on a local branch awaiting the user's review and are not in this file. The run table and the pass/fail criteria are fixed in `EXPERIMENTS.md`; change them only
through its dated Amendments section.

| File | Role |
|---|---|
| `mamba/ssm_ref.py` | Reference scan. Every faster backend is judged against it. |
| `mamba/ssm.py` | `SelectiveSSM`: parameters, init, ablation switches, and the `SCANS` registry (`ref`, `fast`, `kernel`) |
| `mamba/ssm_scan.py` | `fast`: chunked recursive-doubling scan with hand-written backward (CPU and GPU, PyTorch) |
| `mamba/ssm_lanes.py`, `mamba/ssm_triton.py` | CPU spec of the kernel's per-lane algorithm; the Triton kernel (`kernel`, GPU only) |
| `mamba/block.py`, `mamba/model.py` | RMSNorm, mixer, residual block, `MambaLM`, one-token `step()` |
| `mamba/baseline.py`, `mamba/data.py` | Matched RoPE transformer; Selective Copying, Induction Heads, MQAR, text and BPE data (task formats unconfirmed) |
| `mamba/train.py`, `mamba/eval.py` | Resumable fp16-AMP training loop; evaluation |
| `mamba/ssd_ref.py` | Mamba-2 SSD reference forms (CPU only) |
| `mamba/config.py`, `mamba/utils.py` | Frozen dataclass configs; seeding; `RunLogger` |
| `tests/` | CPU tests run in about 25 s; GPU tests skip without CUDA and Triton |
| `scripts/`, `scripts/planted_bugs/`, `kaggle/`, `results/` | Benchmarks and diagnosis; mutation scripts; Kaggle job builder and jobs; raw T4 and CPU outputs behind REPORT.md |
| `REPORT.md`, `PROJECT_LOG.md`, `EXPERIMENTS.md` | Evidence write-up; decisions and results; the frozen experiment plan |

Open points: the kernel is tuned for nothing (64 programs on 40 SMs at the benchmark shape); the cause of the E2a failures is not diagnosed (no overflow was
observed, only a growing gated product); the E5 learning rates were fixed by Amendment 10 from one-seed 610-step pilots (the two models may be tuned unequally well); E4 needs a version in which the models first learn the task.

Backend contract (all backends share it, so checkpoints never depend on the backend):

    scan(x, delta, A, B, C, D, h0=None, b_disc="euler") -> (y, h_last)
    x, delta (b, l, d)   A (d, n) < 0   B, C (b, l, n)   D (d,)   h (b, d, n)   y in x's dtype, state >= fp32

## Hard constraints

1. Model code never imports `mamba_ssm`, `causal-conv1d` or Hugging Face model classes. `mamba_ssm` appears only in
   `tests/test_external_reference.py` and, optionally, one benchmark. The repo works without it. HF `tokenizers`
   and `datasets` are fine for data.
2. Do not copy code from other Mamba implementations. Papers and docs are fine to read; write the code from the maths.
3. Compute is Kaggle's free tier: 2x Tesla T4 (sm_75, 16 GB each), about 30 GPU-hours a week. No bf16: use fp16 with
   loss scaling, or fp32. Delta, A_bar and the scan state stay in fp32 always.
4. Ask before any GPU job over about 2 GPU-hours, giving the estimate. `PLAN.md` sets the cap for unattended work.
5. Secrets: never ask for, read, print or commit tokens, `kaggle.json`, `.env` or credential files. CLIs may use
   credentials that are already configured.
6. The laptop runs Windows. Any command written for Krishang (README, guides, reports) must work in `cmd.exe`: no `\`
   continuations, no bash-only syntax, `tar -xf` for zips. Use `.venv\Scripts\python.exe` for the project's Python.
7. Flat layout: the package stays at the repo root.

## Facts already checked (do not re-derive or contradict)

- The paper gives only exact ZOH for B_bar (Eq. 4). `B_bar = delta * B` comes from the official code. Cite it that way.
- The paper's text says delta init is Uniform([0.001, 0.1]). The official code, and this repo, use log-uniform.
- Our block matches the official one with the same weights (outputs about 3e-8, worst gradient 3e-7, fp32, CPU).
- At delta=0.1, A=-16, ZOH's B_bar is half of the Euler one. The learned B cannot absorb this, because the ratio
  depends on the channel and B is shared across channels.
- fp16 rounding of A_bar changes the decay rate 1 - A_bar by up to 20% over the delta init range; fp32 by 0.003%.
- Triton 3.6.0 works on sm_75, confirmed on one Kaggle T4 (Job A, `results/t4_job_a_environment.json`). Other Triton versions are untested.
- Paper setups. Selective Copying: L=4096, vocab 16, 16 tokens to memorise, 2 layers, D=64, 400K steps, batch 64, lr 1e-4.
  Induction Heads: train L=256, vocab 16, 2 layers, D=64 for Mamba and 128 for the others, batch 8, Adam without
  weight decay, lr 2e-4 or 1e-3. Two Mamba blocks have about the parameters of one transformer layer at the same width.

## How to work

- For each stage: short plan, derivation where something is subtle, code, tests, run them, log, commit.
- `ssm_ref.py` is the ground truth. Do not change its behaviour. If a fast backend disagrees, the fast backend is wrong
  until an independent check (scalar oracle, closed form, fp64) says otherwise.
- Never loosen a tolerance, skip a test or narrow its inputs to get a pass. If a tolerance is truly wrong, show the
  error analysis in the log first.
- A passing test proves little until it has failed once. After each stage, plant bugs one at a time (off-by-one, dropped
  term, wrong sign, detached gradient, swapped axis, wrong dtype) in a scratch copy and confirm the tests catch them.
  Fix the tests for any survivor. Record the count.
- Check values, not just `isfinite`: fp16 overflow can end in plausible zeros.
- Fix root causes. After three failed attempts at one problem, write down what was tried and move to independent work.
- Keep code small and literal. No speculative options, no empty placeholder files, no wrapper layers with one caller.
  Comments explain why, or map a line to an equation.
- While anything long runs, work on the next independent piece.

## Honesty

- Every number in README, REPORT or a log comes from a run whose config and metrics are saved. Never estimate a result
  and present it as measured. Mark estimates as estimates.
- Say what was not tested. "Runs on CPU" is not "works on the T4".
- Report negative and null results plainly. A difference whose confidence interval includes zero is "not resolved".
- If a paper detail cannot be confirmed from the paper or official code, write "unconfirmed" next to it.

## Git

- Work on a branch, never directly on `main`. Commit at every green stage with a message that says what and why.
- No force pushes, history rewrites or `reset --hard`. Never commit `runs/`, checkpoints, datasets or `notes/`.

## Logs

- `PROJECT_LOG.md` (committed): decisions, results, open questions. Short.
- `notes/INTERNAL_LOG.md` (git-ignored): the detailed record, as tables with these columns and continuing these IDs.
  - Decisions from D10: ID, decision, why, revisit if
  - Bugs from B3: ID, symptom, cause, fix, how it was found
  - Reasoning errors from R7: ID, assumption or argument, why it was wrong, what replaced it
  - Change log: date, change, refs
