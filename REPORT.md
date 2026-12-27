# Report

Mamba (Gu & Dao 2023, arXiv 2312.00752) written from scratch in PyTorch, with the evidence for what works, what was measured, and what was not tested. **Section numbers are stable identifiers** (README.md, PROJECT_LOG.md and EXPERIMENTS.md cite them); the order below is by topic.

| Part | Sections |
|---|---|
| Abstract, summary | Abstract, 0 |
| I. Implementation | 1 selective SSM, 2 fast scan, 3 GPU kernel, 4 Mamba-2 reference forms, 5 throughput and generation on the T4, 29 Mamba-2 SSD Triton kernel, 32 its tile sweep |
| II. Verification | 13 |
| III. Experiments | 14 amendments table, 6 task formats and recipes, 7 Job I (superseded), 9 Job J, 10 Job L, 12 Job M, 19 E5 full run, 20 length evaluation of Job M (exploratory), 21 E5 learning-rate refinement, 11 Job K, 22 E4 diagnostic pilot, 23 C9 test, 24 E1 at 3x the steps (exploratory), 25 kernel tuning, 26 E4 in the Zoology format, 27 MQAR 16-pair pilot (exploratory), 28 MQAR format ablation (exploratory, CPU), 30 C6 at 16 pairs, fresh seeds (Amendment 22), 31 learning success at 16 pairs, 11 seeds per model (Amendment 23), 33 MQAR format ablation, six more seeds (exploratory, CPU) |
| IV. Results by claim | 15 |
| V. Numerical failures: bugs B14 and B15 | 16 (story), 8 (diagnosis, fix, follow-ups) |
| VI. Limitations and compute | 17, 18 |

## Abstract

Mamba's selective state-space layer, block and a small language model were written from scratch in PyTorch, with a reference scan, a chunked PyTorch scan with a hand-written backward and a Triton kernel, each checked against the reference (and the block against the official implementation on the CPU). Nine claims were tested with tiny models on one Kaggle T4 under criteria fixed in advance; every later change is a dated amendment. Two fp16 bugs (B14, an overflow in the gated product; B15, `GradScaler` writing NaN into weights at a tiny loss scale) were found through failed runs and fixed before the comparisons were repeated. Results, each with its scope: length extrapolation on induction heads (C1) is **against** as written (2 of 3 seeds below 0.9 at L=4096), though Mamba stays far above the transformer; selection is **necessary** on Selective Copying (C2); the ablation grid on induction heads hit the ceiling (C3 to C5 not resolved); MQAR (C6) has no reading: neither model learned our original MQAR-style format, and in the Zoology query format both learn 4 pairs (difference not resolved); at 16 pairs, at one learning rate chosen on a transformer pilot, Mamba learned more often than the transformer (7 of 11 runs against 1 of 11, Fisher p = 0.0237; resolved under these settings, not a C6 verdict); at about 2.8M parameters on TinyStories Mamba's validation loss is **lower** by 0.062 +- 0.018 nats (C7, parity not claimed; one dataset, one size, pilot-picked learning rates); and a pre-registered test on fresh seeds found that **removing selective delta lowers induction-heads accuracy at L=4096** (C9, +0.474 +- 0.414, lower end +0.060). Nothing here speaks to scale.

## 0. Summary

**Built.** The selective SSM, the Mamba block and a small language model; a slow reference scan (`mamba/ssm_ref.py`, the ground truth), a chunked fast scan with a hand-written backward (`mamba/ssm_scan.py`), and a Triton GPU kernel (`mamba/ssm_triton.py`) validated on one Kaggle T4 (Triton 3.6.0, torch 2.11.0+cu130) only; a matched RoPE transformer; synthetic tasks (induction heads, Selective Copying, MQAR-style recall); an fp16-AMP training loop; Mamba-2 reference forms (CPU only, no speed claims). The model code does not use `mamba_ssm`, `causal-conv1d` or Hugging Face model classes (tested, section 13).

**Checked.** Each faster scan is judged against the reference (fp64 to 1e-10, fp32 to 1e-5) and the block against the official implementation's CPU reference scan (outputs about 3e-8, worst gradient 3e-7, fp32; this does not test the official GPU kernel). Bugs were planted one at a time to see whether the tests notice (section 13).

**Run.** Experiments E1 to E5 as fixed in EXPERIMENTS.md, with every change recorded as a dated amendment (section 14). The first batch of Mamba runs failed numerically in fp16 in 6 of 9 runs; the cause (bug B14, an fp16 overflow in the mixer) and a second bug (B15, a `GradScaler` that writes NaN into the weights at a tiny loss scale) were found and fixed, and the 9 runs repeated: 0 of 9 failed (section 16).

**What the results say (details and wording rules in section 15).** C1 (length extrapolation): "against" as the criterion is written (Mamba at L=4096 with the learning rate the rule picks: 0.473 / 0.935 / 0.793, two of three seeds below 0.9), with the Mamba-minus-transformer difference resolved and positive. C2 (selection is necessary for Selective Copying): "for" on one task, one learning rate, 3 seeds; the all-fixed model reaches sequence accuracy 0.000 in every seed against 1.000 for default Mamba. C3 to C5 (ablations on induction heads): **not resolved, because the task is at the ceiling** (the all-fixed model also reaches 1.000 there). C6 (MQAR): no reading. Neither model learned our original MQAR-style format (23 of 24 runs); in the Zoology query format (Amendments 17, 18, section 26) both models learn 4 pairs (Mamba 0.990 to 0.999, transformer 1.000; difference -0.005 +- 0.011, "not resolved") and neither learns 16 (0.000, "not assessable"). At 16 pairs with 90,000 steps and lr 3e-3 (chosen on one transformer pilot run), 11 fresh seeds per model (Amendment 23, section 31): Mamba learned in 7 of 11 runs, the transformer in 1 of 11, Fisher two-sided p = 0.0237, **resolved under these settings; not a C6 verdict**, and likely a poor learning rate for the transformer. C7 (language-model parity at small scale): Mamba's validation loss is lower by 0.062 +- 0.018 nats (3 seeds, each model at its own pilot-picked learning rate); the difference is resolved, so parity within +-0.05 is not claimed. This holds under three conditions: one dataset (TinyStories, BPE-4096), one size (about 2.8M parameters, 6,100 steps), and learning rates picked by one-seed 610-step pilots, so the two models may be tuned unequally well. A symmetric refinement of the rates (Amendment 12, section 21) changed neither pick, so this reading stands. C8: measured once (section 5). An exploratory length evaluation of the induction-heads checkpoints (section 20) suggests that removing selective delta hurts accuracy beyond the training length. That hypothesis was pre-registered as C9 and tested on fresh seeds 3 to 7 (Amendment 14, section 23): **"for"**, default minus no-delta at L=4096 +0.474 +- 0.414 (lower end +0.060), on one task, one training length and one model size.

**Main limits (section 17).** Tiny models, step counts far below the papers', 3 seeds, one GPU type and one Triton version; several causes of the gaps to the paper are untested.

# Part I. Implementation

## 1. The selective SSM

### 1.1 Continuous system

Each of the $d_\text{inner}$ channels carries its own $N$-dimensional state with diagonal $A$:

$$h'(t) = A\,h(t) + B\,x(t), \qquad y(t) = C\,h(t) + D\,x(t).$$

With $A_n = -(n+1)$, $n = 0,\dots,N-1$ (S4D-Real), component $n$ decays with time constant $1/(n+1)$.
The parameter stored is $\log(-A)$, so $A$ stays negative under any update.

### 1.2 Discretisation

Hold $x$ constant over a step of length $\Delta$ and integrate exactly (zero-order hold):

$$h(t+\Delta) = e^{\Delta A}h(t) + \Big[\int_0^{\Delta} e^{sA}\,ds\Big] B\,x
\quad\Rightarrow\quad \bar A = e^{\Delta A},\qquad \bar B = A^{-1}(e^{\Delta A}-1)\,B .$$

This is Eq. 4 of the paper. The official code keeps exact $\bar A$ but uses $\bar B = \Delta B$, the first
term of the expansion in $z = \Delta A$. (The paper's text does not mention this.) The ratio between the two is

$$\frac{\bar B_\text{ZOH}}{\bar B_\text{Euler}} = \frac{e^{z}-1}{z} = 1 + \frac z2 + O(z^2).$$

| $\Delta$ | $n=0$ ($A=-1$) | $n=15$ ($A=-16$) |
|---|---|---|
| 0.001 | 0.9995 | 0.992 |
| 0.01 | 0.995 | 0.924 |
| 0.1 | 0.952 | 0.499 |

So at the top of the $\Delta$ init range the simplified form drives the fastest state component about twice
as hard as exact ZOH. The learned $B_t$ cannot absorb this exactly, because the ratio depends on the channel
(through $\Delta$) and $B_t$ is shared across channels. Whether it matters for quality is an
empirical question; `b_disc="zoh"` makes it testable.

For constant input the steady state is $\bar B x/(1-\bar A)$. Under ZOH this is $-Bx/A$ whatever $\Delta$ is.
Under the simplified form it grows with $\Delta$.

### 1.3 Selectivity

In S4, $\Delta$, $B$ and $C$ are fixed and the layer is a convolution. Here they are functions of the input:

$$h_t = \bar A_t h_{t-1} + \bar B_t x_t, \qquad y_t = C_t h_t + D x_t .$$

$\Delta_t$ acts as a gate. Large $\Delta_t$ gives $\bar A_t \to 0$ and the state is overwritten; small $\Delta_t$
gives $\bar A_t \to 1$, $\bar B_t \to 0$ and the token is ignored. With $N=1$, $A=-1$, $B=1$ and
$\Delta_t = \mathrm{softplus}(v_t)$ this is exactly a gated RNN with gate $\sigma(v_t)$ (the paper's Theorem 1,
checked in `test_theorem_1_gated_rnn`).

### 1.4 Initialising $\Delta$

$\Delta = \mathrm{softplus}(Wz + b)$, with $b = \mathrm{softplus}^{-1}(\Delta_0)$ and $\Delta_0$ log-uniform in
$[10^{-3}, 10^{-1}]$. The memory length of the slowest component is about $1/\Delta_0$ steps, so log-uniform
sampling spreads channels evenly over the scales from 10 to 1000 steps. The paper writes
$\mathrm{Uniform}([0.001, 0.1])$; the official code samples log-uniformly, and so does this repo.

### 1.5 Why the state stays in fp32

Memory length is set by $1-\bar A$, and fp16 numbers just below 1 are spaced $2^{-11} \approx 4.9\times10^{-4}$
apart. For $A=-1$ and $\Delta \in [10^{-3}, 10^{-1}]$, rounding $\bar A$ to fp16 changes $1-\bar A$ by up to 20%
(worst near $\Delta = 1.22\times10^{-3}$). In fp32 the worst case is 0.003%. So $\Delta$, $\bar A$ and $h$ are
computed in fp32 even under fp16 autocast.

## 2. The fast scan (`mamba/ssm_scan.py`)

### 2.1 Forward: recursive doubling inside chunks

Per state component, $h_t = a_t h_{t-1} + b_t$ with $a_t = e^{\Delta_t A}$ and $b_t = g_t B_t x_t$
($g = \Delta$ for the simplified $\bar B$, $g = (e^{\Delta A}-1)/A$ for ZOH). Pairs compose associatively,
$(a_2,b_2)\circ(a_1,b_1) = (a_2a_1,\ a_2b_1+b_2)$, so all prefixes of a chunk of $K$ steps come from
$\lceil\log_2 K\rceil$ rounds of "combine with the element $s$ steps back", $s = 1, 2, 4, \dots$.
The closed form $e^{S_t}\sum_s e^{-S_s}b_s$ with $S=\mathrm{cumsum}(\Delta A)$ is not used: $e^{-S_s}$
overflows fp32 once $|S|>88$, which at $A=-16$, $\Delta=0.1$ takes 56 steps. Doubling multiplies only numbers in
$(0,1]$, so products may underflow to 0 (the right limit) but cannot overflow.

### 2.2 Backward

With $\lambda_t = \partial L/\partial h_t$ (total, through all later steps and the output),
$\lambda_t = g^y_t C_t + a_{t+1}\lambda_{t+1}$, $\lambda_L = g^y_L C_L + g^h$: the same recurrence in reverse time, so the
forward primitive is reused on flipped tensors. The parameter gradients are sums of $\lambda$ times local
derivatives (formulas in `PLAN.md`, Stage 1, and in the docstring). ZOH adds $\partial g/\partial A = \Delta^2\varphi(z)$ with
$\varphi(z) = (ze^z - (e^z-1))/z^2$, which cancels badly near 0, so below $|z|=0.2$ a Taylor series (terms through $z^{12}$) is used. An earlier version stopped at $z^7$; that left a relative error of about
$10^{-11}$ just inside the switch and showed up as a $6\times10^{-13}$ error in the ZOH $\partial L/\partial A$ (found in review).
Test `test_phi_is_accurate_elementwise` covers both branches and the join.

### 2.3 Memory

Only the state at the start of each chunk is saved; backward recomputes a chunk's states from it, and hands
$a_0\lambda_0$ (its $\partial L/\partial h_0$) to the previous chunk as the extra gradient on that chunk's last state.
The recurrence is not inverted to recover old states (dividing by a small $a_t$ amplifies rounding).
A first version kept the boundary states as views of whole chunk tensors, which held every state alive during
the forward pass (found in review; fixed with `.clone()`, checked by `test_chunk_boundary_states_do_not_pin_whole_chunks`).
Forward and backward do still create $O(b\cdot K\cdot d\cdot n)$ temporaries per chunk. **Peak memory (forward + backward) was not measured on the CPU**; on the T4 the benchmark's peak is in section 3.3. The bytes saved for backward were measured here, with `saved_tensors_hooks`, counting each saved tensor's `numel * element_size` (b=2, l=512, d=32, n=16, fp32; storing every state would be 2.10 MB). Counting the underlying storage instead (the committed test's metric, which also catches small views of big tensors) gives 0.43 MB for the fast scan and 347 MB for the reference, whose saved tensors are views into large buffers:

| backend | bytes saved for backward | largest single tensor |
|---|---|---|
| reference (autograd) | 12.25 MB | 4 KB |
| fast, chunk 64 | 0.43 MB | 0.13 MB |

### 2.4 Checks

Against `ssm_ref.py`, for both discretisations, with $h_0$, with random $g^y$ and $g^h$: outputs, final state and
all seven gradients agree to 1e-10 (fp64) and 1e-5 (fp32), norm-wise relative. The measured fp64 agreement of a spot check
(chunk 1, 3, 64) was below 1e-15 on outputs and 8e-16 on every gradient. On a Kaggle T4 (Job A, fp64 and fp32 on cuda, one shape) the worst
error was 4e-16 (euler) and 1.3e-13 (zoh, before the series fix above) in fp64, and 4e-7 / 6e-7 in fp32. Double backward is blocked
(`once_differentiable`): the saved boundary states are constants, so a second derivative would have been silently wrong. Also tested: `gradcheck`, chunk sizes from 1 to larger than $L$, $L$ not a multiple of the chunk, carried
state, fp16 inputs, extreme $\Delta$, $L$ up to 8192 (marked `slow`), and `MambaLM` with `scan="fast"` against `scan="ref"`.
Bugs planted one at a time in a scratch copy (`scripts/planted_bugs/plant_scan.py`): 38, all caught. Six further mutants were
discarded as no-ops or equivalent (listed in that script; e.g. Python slices clamp, autograd casts returned gradient dtypes itself).

### 2.5 CPU timing (forward + backward, b=1, d=128, n=16, torch used 4 threads; median of 3, `scripts/bench_cpu_scan.py`)

| L | reference | fast (chunk 64) | ratio |
|---|---|---|---|
| 256 | 0.141 s | 0.032 s | 4.4x |
| 1024 | 1.021 s | 0.126 s | 8.1x |
| 4096 | 5.083 s | 0.626 s | 8.1x |

Chunk sweep at L=4096 (median of 3, [min, max] in `notes/bench_cpu_scan.json`; the numbers are also in `results/cpu_bench_scan.json`): 8: 1.28 s, 16: 0.95, 32: 0.72, 64: 0.57,
128: 0.63, 256: 0.68, 512: 0.95. Chunks 8-32 and 512 are clearly slower than 64, and 256 (min-max 0.68-0.71 s) is slower than 64 (0.56-0.57 s) in this run; **64 and 128 are not resolved** from each other
(their repeat spreads overlap, 0.51-0.66 against 0.56-0.57; the same L=4096, chunk-64 configuration gave 0.63 s in the first table and 0.57 s in the sweep).
64 is kept as the default because it has the lowest median, not because it is shown to be better than 128. The ratios above are single
runs of 3 repeats without a confidence interval. CPU only; the best chunk on a T4 is not known.

## 3. The GPU kernel (`mamba/ssm_triton.py`, backend `"kernel"`)

### 3.1 Design

One lane is a (batch, channel) pair with its $n$ states. A Triton program owns one batch element and 16 channels, holds their
$(16\times n)$ state tile in registers and steps through time; $\bar A$, $\bar B$ and $C^\top h$ are formed in registers, so no tensor of
size $l\cdot d\cdot n$ is ever written to global memory. Forward stores the state at every $K$-th step. Backward visits chunks last to first, recomputes
the chunk's states into a per-program scratch of $K\times16\times n$ floats (Triton has no per-thread indexable array, so this is global memory; its total size is
$b\,d\,K\,n\cdot4$ bytes, 4 MiB at the benchmark shape, independent of $l$), then runs $\lambda$ backwards exactly as in §2.2. The algorithm was written
first as plain per-lane Python loops (`mamba/ssm_lanes.py`) and checked in fp64 against the reference to 1e-10 (18 planted bugs, 0 survivors: `scripts/planted_bugs/plant_lanes.py`).
$dB$ and $dC$ sum over channels, which sit in different programs, so they are accumulated with `atomic_add`: the order of additions varies from run to run, so their last bits are not reproducible;
everything else (including $dA$, $dD$, which use per-program partials reduced by torch) is bit-reproducible, and a test checks exactly that split on the GPU.
Partials for $dB$, $dC$ instead would need $b\,l\lceil d/16\rceil n$ floats (about 0.5 GB at $b=8$, $l=16384$, $d=1024$, $n=16$): the $l$-sized traffic the kernel exists to avoid.
Inputs may be fp16; state, $\Delta$, $\bar A$ and all accumulators are fp32. The layout is $(b,l,d)$; a length-last layout and the cost of transposes were **not measured**.

### 3.2 What was run, and where

All GPU evidence is from **one machine type**: a Kaggle Tesla T4 (sm_75, 15 GB, driver 580.178.04), `cuda:0`, Triton 3.6.0, PyTorch 2.11.0+cu130, Python 3.13.16.
Nothing is known about other GPUs, Triton versions or devices. The kernel was never executed before its first T4 run: a Triton CPU interpreter could not be installed in the sandbox.
Raw results are in `results/`.

- Environment check (Job A): Triton compiles and runs loop-carried recurrences (fp32 and fp16 inputs) correctly on sm_75, despite its README listing 8.0+; `nvcc` 13.0 present; a `load_inline` CUDA extension builds.
- Correctness (Job B; re-run on commit 8be89e2, whose kernel, `ssm.py` and kernel-test files are byte-identical to the final tree, with the same result, 153 passed, 1 skipped): `tests/test_ssm_kernel.py`, 153 passed, 1 skipped (the test of the CPU error message, which cannot run where a GPU exists).
  It covers $n\in\{1,3,4,5,12,16,24,48,64,100,128,256\}$ (power-of-two and padded tiles, 1, 2 and 4 warps), $l\in\{1,7,64,65,200\}$, both discretisations,
  fp32 to 1e-5 against the reference on the same device, fp16 inputs with an fp32 state to 1e-3 (outputs and all gradients), fp16 $x$ with fp32 $\Delta$ as under autocast,
  $d=512$ (32 programs sharing the atomics) to 1e-4, extreme $\Delta$, non-contiguous inputs, chunk sizes 1, 5, 16 and longer than $l$, a `MambaLM` forward/backward, and the reproducibility split above.
  The machine has two T4s; the test with all tensors on `cuda:1` while `cuda:0` is current ran and passed.
- Bugs planted in the kernel (Job C): 32 planted one at a time, 28 caught, 4 survived. Survivors, by hand: removing either `debug_barrier` (the scratch store and load use identical index layouts, so each thread
  reads what it wrote; the barriers are defensive and their necessity is **not demonstrated**); removing the mask on the `dB` atomic (it adds exact zeros from padded lanes; the only effect is an out-of-bounds atomic at the very end of the buffer, invisible to value checks; the mask is kept);
  returning `dh0` in fp32 instead of the input's dtype (autograd casts it back, so unobservable).

### 3.3 Benchmark (T4, fp32, forward + backward, b=2, d=512, n=16, default chunk 64)

`scripts/bench_scan.py`; median over 10 repeats (3 for the reference) with min and max, after one warm-up, `cuda.synchronize()` around each call, peak memory reset per case.
"Peak memory above inputs" is the peak allocation minus what the input tensors occupy, so it includes the outputs and gradients, which are $(b,l,d)$ tensors in every backend.
The reference is not run beyond $L=4096$ (it takes seconds per call; this is a time choice, no out-of-memory occurred).

| L | reference (ms) | fast (ms) | kernel (ms) | kernel vs fast | peak MiB: ref / fast / kernel |
|---|---|---|---|---|---|
| 256 | 182.3 | 25.3 | 1.32 | 19x | 52 / 48 / 9 |
| 1024 | 639.0 | 87.8 | 3.67 | 24x | 208 / 58 / 22 |
| 4096 | 3506 | 353.3 | 12.96 | 27x | 833 / 113 / 73 |
| 16384 | not run | 1425 | 50.88 | 28x | - / 320 / 280 |

(Full table with min/max in `results/t4_bench_scan.json`, plot in `results/t4_bench_scan.png`.) A repeat in a later session (`results/t4_bench_scan_repeat_final_tree.json`) agreed within 4% for the kernel and fast scan at L >= 512, but gave 2.04 ms instead of 1.32 ms for the kernel at L=256 and 8-22% slower for the reference; the kernel-vs-fast ratio over both sessions is 12-28x (12x only at L=256, 20-28x from L=512 up). Session-to-session variation on Kaggle is therefore not negligible at small sizes. Caveats: one shape and one dtype; the grid is only
$b\cdot d/16 = 64$ one-warp programs on a 40-SM T4, so the kernel is latency-bound and the ratios hold for this under-filled shape only; timings include Python and autograd overhead.
The kernel's time is linear in $L$ (sequential in time inside a program). At $L=16384$ the kernel's peak is dominated by the $(b,l,d)$ tensors (outputs, gradients), not by anything $l\cdot d\cdot n$:
the memory advantage over the fast scan is real at short and medium $L$ (73 vs 113 MiB at 4096) and small at 16384 (280 vs 320 MiB).

## 4. Mamba-2: state-space duality, reference forms (`mamba/ssd_ref.py`)

Reference only: three forms of one layer on CPU, tested to agree. No performance claim of any kind is made for it.

### 4.1 The layer

Mamba-2 restricts $A$ to a scalar per head, $A_t = a_t I$ with $a_t = e^{\Delta_t A_h}\in(0,1]$. Per head (width $p$) with state size $n$:

$$H_t = a_t H_{t-1} + B_t \tilde x_t^\top,\quad y_t = C_t^\top H_t + D x_t,\qquad \tilde x_t = \Delta_t x_t,\quad H_t\in\mathbb R^{n\times p}.$$

($\tilde x = \Delta x$ is the simplified $\bar B = \Delta B$ of §1.2.) Here $B_t, C_t\in\mathbb R^n$ are shared by all heads (one group).
With $A$ constant over the $n$ states and over the $p$ channels of a head, this is exactly a selective scan with $d = h\cdot p$
channels: `test_recurrent_equals_the_repos_selective_scan` checks that against `ssm_ref.py`.

### 4.2 Quadratic form

Unrolling gives $H_t = \sum_{s\le t} (a_{s+1}\cdots a_t) B_s\tilde x_s^\top + (a_1\cdots a_t)H_0$. With $S_t=\sum_{r\le t}\log a_r$:

$$y = \big(M \circ (C B^\top)\big)\tilde x + Dx,\qquad M_{ts} = e^{S_t - S_s}\ (s\le t),\ 0\text{ otherwise}.$$

This is masked attention whose scores are $C_t\cdot B_s$ and whose mask is the decay. $M$ is 1-semiseparable: every block strictly
below the diagonal equals $e^{S_t}e^{-S_s}$, rank 1 (tested with `matrix_rank`), although $M$ as a whole has full rank.
The code forms $S_t-S_s$ first (always $\le 0$ where kept) and only then exponentiates; $e^{-S_s}$ alone would overflow.

### 4.3 Chunked form

Chunks of $Q$ steps: inside a chunk use the quadratic form (cost $Q^2$, no state needed); between chunks only the $n\times p$ state moves,
$H_c = e^{S_{c,\mathrm{end}}} H_{c-1} + \sum_{s\in c} e^{S_{c,\mathrm{end}}-S_s} B_s\tilde x_s^\top$ (with $S$ measured from the chunk start), and chunk $c$'s output adds
$e^{S_t}C_t^\top H_{c-1}$. $Q=1$ is the recurrence, $Q\ge l$ is the quadratic form.

### 4.4 Checks

All three forms agree to 1e-10 in fp64 (outputs and final state, with and without $H_0$, chunk sizes 1, 2, 5, 8, 23 and 100 on $l=23$, so
divisors, non-divisors and chunk > length), `gradcheck` passes for the chunked form, it is causal, and in fp32 at $l=1024$ with decay down to
$\sim e^{-10^4}$ the chunked form stays finite and within 1e-4 of the fp64 recurrence. Bugs planted one at a time (`scripts/planted_bugs/plant_ssd.py`): 16 planted, 0 survivors.
Not done: multiple groups for $B, C$, the paper's other parametrisations, a GPU implementation, any timing.

## 5. Training-step throughput and generation cost on the T4 (Jobs D and E)

One Kaggle T4, fp16 autocast + GradScaler, AdamW step included, median of 8 steps after 3 warm-up steps, single run per cell (`scripts/bench_train_step.py`,
raw data `results/t4_bench_train_step*.json`). Parameter counts are matched to within 3% (transformer = SwiGLU width chosen to match). These measure speed, not quality.

| preset (batch x L) | Mamba, kernel | transformer | Mamba, PyTorch fast scan |
|---|---|---|---|
| induction heads (8 x 256) | 8.4 ms | 8.9 ms | 48 ms |
| induction heads (64 x 256) | 13.4 ms | 10.2 ms | 351 ms |
| selective copy (64 x 512) | 25.7 ms | 18.9 ms | 679 ms |
| selective copy (16 x 4096) | 63.8 ms | 71.8 ms | 1419 ms |
| selective copy (64 x 4096) | 199 ms | 283 ms | 6018 ms |
| MQAR (64 x 256) | 12.6 ms | 9.9 ms | 341 ms |
| LM d=256, 4 layers, vocab 4096 (32 x 512) | 118 ms | 88 ms | 2996 ms |

At these small sizes the kernel's step time ranges from 6% below to 36% above the SDPA transformer's for L <= 512 and is 11-30% below at L = 4096, and it is 22-30x faster than the PyTorch scan (5.8x for the smallest case, 8 x 256).
No claim is made beyond this machine, these sizes and eager PyTorch.

Single-token generation (eager, batch 1, d=256, 4 layers, fp32, 50 steps, `scripts/bench_generate.py`): Mamba 2.93-2.95 ms/token at every context from 256 to 16384
with a fixed 152 KiB of state; the transformer with a KV cache goes from 4.25 ms (context 256) to 13.4 ms (16384), its cache from 2 MiB to 128 MiB.
At this size the Mamba figure is dominated by launch overhead (it does not move at all), so it says nothing about large models or about CUDA-graph inference.

Training path check (Job D): a 300-step fp16-AMP run on a tiny Selective Copying task (L=64) ran without skipped steps (loss scale stayed at 65536, finite gradients), and the kernel and fast backends gave
the same loss at every logged step to 3 digits (e.g. 1.8324 at step 50). In that run the transformer learned (token accuracy 0.55, chance 0.17) and Mamba stayed at chance (0.18) after 300 steps;
the diagnosis is below.

Diagnosis of the Mamba-at-chance smoke run (`scripts/diagnose_smoke_copy.py`, `results/cpu_diagnosis_selective_copy_smoke.json`). The same config rerun on the CPU in fp32
(no autocast, no loss scaling) reproduces the GPU fp16 run: at every logged step the loss agrees to 4 digits (1.8324 vs 1.8324 at step 50) and so does the gradient norm (0.8551 vs 0.8553).
fp16 AMP is therefore not the cause. Final CPU results (chance: loss ln 6 = 1.792, token accuracy 1/6 = 0.167): Mamba L=64, 300 steps: loss 1.793, accuracy 0.183 (as on the GPU);
Mamba L=24, 300 steps: 1.467 / 0.366; Mamba L=64, 1000 steps: 1.276 / 0.309; transformer L=64, 300 steps: 1.089 / 0.554 (as on the GPU). So Mamba does learn this task, more slowly than the
transformer, and more slowly the longer the sequence (more noise tokens between the data and the output slots) and the shorter the training; 300 steps at L=64 is simply too little. One seed per cell, so differences
between cells are indicative only. This says nothing about the paper-scale task.

Learnability check before the experiments (Job F, `results/t4_learnability_check_job_f.json`; one seed, 10% of the planned steps, lr 1e-3, fp16 AMP, kernel scan; not experiment results). Chance token accuracy: induction 0.067, selective copy 0.071, MQAR 0.031.

| task | Mamba (steps; eval loss / token acc) | transformer |
|---|---|---|
| induction heads L=256 | 5000; 0.000 / 1.000 (leaves chance between steps 2000 and 3000) | 5000; 2.713 / 0.047 (chance throughout) |
| selective copy L=512 | 2000; 2.418 / 0.171 (still falling) | 2000; 1.342 / 0.379 |
| selective copy L=4096 | 2000; 2.639 / 0.075 (flat at chance) | 2000; 1.637 / 0.304 |
| MQAR L=256, 16 pairs | 3000; 2.859 / 0.151 | 3000; 2.544 / 0.152 |

The transformer baseline not learning induction heads in 5000 steps means the baseline needs its own check before any comparison (see `EXPERIMENTS.md`, Amendment 1). Total job time 583 s on one T4.

# Part II. Verification

## 13. Verification

What was done to find out whether the code is right (all numbers are from `PROJECT_LOG.md`, `REPORT.md` sections 2 to 4 and the test suite; "planted" = a bug put in by hand in a scratch copy, one at a time, to see whether a test fails):

| Level | Check | Result |
|---|---|---|
| Scan, CPU | fast scan against `ssm_ref.py`: outputs, final state, all seven gradients | fp64 to 1e-10, fp32 to 1e-5; 38 planted bugs, 0 survivors (6 further mutants: section 2) |
| Block, official code | block and scan against state-spaces/mamba commit e9594ce, same weights, fp32, CPU (the official CUDA scan replaced by their CPU reference) | outputs about 3e-8, worst parameter gradient 3e-7; 20 planted bugs, all caught after two tests were fixed (the first pass caught 18) |
| Kernel algorithm | per-lane CPU spec (`ssm_lanes.py`) against the reference | 1e-10 in fp64; 18 planted bugs, 0 survivors |
| Kernel on the GPU | `tests/test_ssm_kernel.py` on a Tesla T4 (Job B, run twice; second run on commit 8be89e2) | 153 passed, 1 skipped both times; 32 planted kernel bugs: 28 caught, 4 survived and were classified by hand (section 3) |
| Training code | Stage 4 code (tasks, baseline, training loop, evaluation) | 31 planted bugs, 0 survivors (2 equivalent mutants discarded) |
| Mamba-2 reference forms | recurrent, quadratic and chunked forms equal in fp64 | 16 planted bugs, 0 survivors |
| Experiment tooling (added with the experiments) | `analyze_e4.py` (7 mutations; one survived the first tests, a test was added), `run_experiment.py` variants (8 caught of 8 after one test was tightened), `analyze_e3.py` (10 of 10 after the first tests missed 5), `pick_e5_lr.py` (10 of 10 after the first tests missed 3), `make_all_tables.py` (6 of 6 after one miss), the forbidden-import test (4 of 4) | planted in scratch copies; the survivors of the first test versions were fixed in the tests, not the code |
| Amendment 23 tooling (worker, driver, analysis; section 31) | `scripts/planted_bugs/plant_a23.py`, rerun in full on a Kaggle CPU session (job plant23, commit 4299ebb, 2026-12-27; `results/a23_planted_bugs/`) | 28 planted; 1 is equivalent (`train()` clips `stop_at`, so a chunk past the end changes nothing) and survived as expected; **27 of the other 27 caught**, 2 of them only by the tests not finishing within 900 s (a resume or rerun loop). The first run (2026-12-25) caught 25: the 2 real survivors (the budget boundary at exact equality, a verdict at p < 2 alpha) led to two stronger tests |
| Imports | `tests/test_no_forbidden_imports.py`: nothing under `mamba/` imports `mamba_ssm`, `causal_conv1d` or `transformers` (static, lazy and string imports); `huggingface_hub` appears only as the checkpoint-upload helper in `mamba/train.py` and is pinned there | passes |
| Tables | `tests/test_make_all_tables.py`: every committed analysis or tables file in `results/` equals a regeneration from the committed raw runs (line endings ignored; `params_all_finite` of Job J ignored because it came from checkpoints that are not committed) | passes. Not covered: `e1_e2a_health.json` (needs checkpoints), the plots, raw `t4_*.json` |

Not verified: the official GPU kernel against ours (the comparison used their CPU reference); other GPUs, Triton or torch versions; the kernel's tuning (64 programs on 40 SMs at the benchmark shape). The CPU test suite and its last result are in PROJECT_LOG.md; 154 GPU tests and 1 test that needs `mamba_ssm` skip on the laptop.

# Part III. Experiments

## 14. Amendments to the run plan

EXPERIMENTS.md fixes the run table and the pass/fail criteria before any run; every later change is a dated amendment. "Written" says whether the text was written before or after the results it affects were known. Amendments 6b, 6c, 9 and 18 are operational only (caps, budget rules, relaunches): they change no criterion. Amendment 16 tunes the kernel and has no criterion.

| # | Date | Subject | Written |
|---|---|---|---|
| 1 | 2026-12-11 | learnability check at 10% of the steps and what to change | before any real run |
| 2 | 2026-12-11 | E1 evaluation size, transformer fallback, exact run settings | before any real run |
| 3 | 2026-12-11 | equal batch for E1, E2b deferred, wording of criteria | before the runs it covers (Job I) |
| 4 | 2026-12-14 | repeat the 9 Mamba runs with the B14 fix; health rule (4a) | **after** Job I results and the B14 diagnosis; before the repeat (Job J) |
| 5 | 2026-12-15 | E5 learning-rate pilot (3e-4, 1e-3, 3e-3) and its rule | before the pilot |
| 6 | 2026-12-15 | E4 run settings, budget cap, no composite C6 verdict | before the E4 runs |
| 6b | 2026-12-15 | E4 relaunch, total cap 3.6 GPU-h, gate runs reused | **after** the first launch's two runs; operational |
| 6c | 2026-12-15 | second E4 relaunch, measured costs, plain budget rule; note: cap 3.9 GPU-h | **after** four E4 runs; operational |
| 7 | 2026-12-15 | E3: C2 rule (for / against / not resolved), all-fixed arm, option A grid | before any all-fixed or ablation run (the default arm already existed and is named) |
| 8 | 2026-12-15 | E5 pilot extended to 1e-2 and 3e-2 | **after** the first pilot (best at the edge of the grid); before the extension runs |
| 9 | 2026-12-15 | caps carry 10% margin; projections use 1.1 x measured time | **after** E4 overran its cap by 0.9%; operational |
| 10 | 2026-12-15 | E5 learning rates (Mamba 1e-2, transformer 3e-3), cost and cap | **after** the pilots; before any full E5 run |
| 11 | 2026-12-15 | exploratory length evaluation of Job M's checkpoints; erratum 2026-12-17 (the L=256 check reused Job M's sequences, so the match is exact) | **after** the Job M ceiling was seen; before the evaluation; cannot settle C3 |
| 12 | 2026-12-17 | symmetric E5 learning-rate refinement (Mamba 5e-3, 2e-2; transformer 2e-3, 5e-3); rerun of a model only if its pick changes; both C7 readings reported | **after** the full E5 and its C7 reading; before the refinement runs |
| 13 | 2026-12-17 | E4 diagnostic pilot: a setup in which the transformer learns MQAR (4 and 8 pairs, 3 learning rates, seed 3, 6,000 steps); not a test of C6 | **after** the E4 results; before the pilot |
| 14 | 2026-12-17 | C9, pre-registered test of the delta hypothesis: default against no-delta at L=4096, fresh seeds 3 to 7; all-fixed arm dropped on cost | **after** the exploratory length evaluation (section 20); before any run it covers |
| 15 | 2026-12-18 | E1 Mamba at 3x the steps (150,000), seeds 0 to 2; exploratory, cannot change C1 (section 24) | **after** C1's reading; before the runs |
| 16 | 2026-12-18 | kernel launch parameters tuned on one T4 (channels per program, warps); new default BD 64, 4 warps (section 25) | before the sweep; no criterion involved |
| 17 | 2026-12-18 | E4 redone in the Zoology query format at 4 and 16 pairs, both models, seeds 0 to 2; C6's rule unchanged, read per pair count (section 26) | **after** E4 failed and after a one-seed CPU check of the format (transformer only); before the runs |
| 18 | 2026-12-19 | budget rule bounding the overshoot (runs in progress count 1.5x their estimate or their elapsed time); completion of Amendment 17 at 4 pairs, seed 2 (section 26) | **after** job r's results (including seeds 0 and 1 at 4 pairs); before the completion runs |
| 19 | 2026-12-24 | MQAR at 16 pairs, Zoology format: transformer at 3 learning rates and 3x the steps, seed 0; one Mamba run if one rate is learnable; an exploratory pilot, not a test of C6 (section 27) | **after** job r's 16-pair failure; before the runs |
| 20 | 2026-12-25 | factorial CPU ablation of the three MQAR format differences, transformer only, 2 seeds; exploratory (section 28) | **after** a one-seed CPU format check; before the runs |
| 21 | 2026-12-25 | Amendments 19 and 20 moved to Kaggle (19: two GPUs, wall-clock cap; 20: two CPU-only sessions); runs and rules unchanged | before any run of either; operational |
| 22 | 2026-12-25 | C6 at 16 pairs in the Zoology format, lr 3e-3 (A19's pick), 90,000 steps, fresh seeds 1 to 3; 64 pairs only if it fits (section 30) | **after** A19 and A20; before the runs |
| 23 | 2026-12-25 | how often each model learns 16-pair MQAR: 11 fresh seeds per model, Fisher exact on learned counts, early stop fixed in advance, packing 3 runs per T4 (section 31) | **after** A22's results and the packing probe; before the runs |
| 24 | 2026-12-25 | SSD kernel tile sweep on the T4: the default changes only if faster in every benchmark cell (section 32) | before the run |
| 25 | 2026-12-25 | six more seeds of the MQAR format ablation, CPU; exploratory (section 33) | **after** A20's results; before the runs |

## 6. Task formats and training recipes against the papers (checked 2026-12-11)

Wording rule (EXPERIMENTS.md Amendment 3): the E4 task is an "MQAR-style task" and is never described as a Zoology reproduction. We use warmup plus cosine where the Mamba paper uses a constant learning rate.

Sources: Gu & Dao, arXiv 2312.00752, Section 4.1 and Appendix E.1 (HTML version, which has the appendix tables); Arora et al., arXiv 2312.04927 (Zoology), Section 3.2 and Appendices E and F.1.
"confirmed" = stated in that text and equal to the repo; "different" = stated and the repo does otherwise; "not stated" = the text does not say.

**Selective Copying** (`SelectiveCopyTask`, `selective_copy_batch`; used in E2)

| detail | paper | repo | status |
|---|---|---|---|
| sequence length, vocab, tokens to memorise | 4096, 16 "including the white noise token", 16 | E2: L=512 and 4096, vocab 16, 16 | confirmed for L=4096; L=512 is our scale-down (EXPERIMENTS.md) |
| layers, width | 2, D=64 | 2, 64 | confirmed |
| steps, batch, lr | 400K, 64, constant 1e-4 | 20K->40K, 16 or 64, 1e-3 with warmup and cosine | different (declared in EXPERIMENTS.md) |
| layout of the output slots; whether they count in L; whether a marker token uses a vocab id | not stated | outputs at the last 16 positions, inside L, marker id 1, noise id 0, so 14 data values | not stated (our choice). The paper's own count could be 15 data values; chance level would be ln 15 instead of ln 14 |
| positions of the 16 tokens | random spacing (Fig. 2) | uniform without replacement in the first L-16 positions | confirmed in spirit; distribution not stated |

**Induction Heads** (`InductionTask`, `induction_batch`; E1)

| detail | paper | repo | status |
|---|---|---|---|
| train length, vocab, layers | 256, 16, 2 | 256, 16, 2 | confirmed |
| test lengths | 2^6 ... 2^20; attention models only to 2^14 (memory) | 2^8 ... 2^14 | different (subset) |
| width, heads | D=64 Mamba; D=128 and 8 heads for attention (MHA 137K parameters, Mamba 74K) | D=64 both, 2 heads, parameters matched within 3% (66.5K vs 67.9K) | different |
| data | generated fresh every step; fixed random validation sets per length | fresh every step; fixed index-pure evaluation batches | confirmed |
| batch, optimiser | 8; Adam, no weight decay | 8; AdamW with weight decay 0 | confirmed |
| learning rate | constant, 2e-4 and 1e-3, better reported; **attention and Hyena models did not learn at 1e-3**, Mamba did and extrapolated better at 1e-3 | 100-step warmup then cosine to 10% | different (schedule) |
| steps | **204,800 (25 "epochs" of 8192) for Mamba and MHA-Abs, 409,600 for MHA-RoPE/xPos**, 81,920 for H3/Hyena | 50,000 (EXPERIMENTS.md E1 called the paper's count "unconfirmed") | different: 4x and 8x fewer; now confirmed |
| layout of the sequence (special token, query position) | not stated in either paper (it comes from the H3 paper, not re-read) | special token at a uniform random position, successor is the target at the last position | not stated |

**MQAR-style task** (`MQARTask`, `mqar_batch`; E4; not a Zoology reproduction)

| detail | Zoology | repo | status |
|---|---|---|---|
| keys and values | keys = first half of the vocabulary, values = second half; D pairs placed first (first 2D positions) | same | confirmed |
| second occurrence | every one of the D keys is queried once, at a distance drawn from a power law (alpha = 0.1) over positions [2D, N) | n_queries <= n_pairs (E4: pairs/2), uniform positions in [2P, L) | different |
| value after the query key | the value follows the key in the input (the bigram appears twice); loss on the value | the key appears alone; the target is the value at the key's position | different (next-token target is the same) |
| vocabulary | 8,192 | 65 (32 keys, 32 values, filler) | different |
| N and D | N=256, D in {N/32, N/16, N/8, N/4} = {8, 16, 32, 64} | N=256, pairs in {4, 8, 16, 32} | different |
| training | fixed set of 100,000 training and 3,000 evaluation points, 64 epochs; batch 16 at N=256; AdamW weight decay 0.1, 10% linear warmup, lr swept over {1e-4, 4.6e-4, 2.2e-3, 1e-2}; two layers each with mixer and MLP, attention with 1 head | fresh data every step, batch 64, one lr (1e-3), Mamba blocks without separate MLP, 2 heads | different |
| models compared | gated convolutions, RetNet, attention; Mamba is mentioned only as related work | Mamba vs matched transformer | not in the paper |

What follows for EXPERIMENTS.md (none of this is changed here, because pushed criteria depend on it; each needs an amendment before the real runs):
1. E1 steps: the paper's own Mamba result is at 204,800 steps; 50,000 is a quarter. The paper trains the attention models at lr 2e-4 and they did not learn at 1e-3, so the lr 1e-3 transformer precondition run is expected to fail and lr 2e-4 is the one to watch.
2. E1 learning-rate schedule: constant in the paper, warmup and cosine here.
3. E4 differs from Zoology in five ways (table); it is an MQAR-style task and its results must not be described as reproducing Zoology.
4. E2: whether the paper's vocabulary of 16 contains a marker token is unknown; this changes chance level (ln 14 vs ln 15) and nothing else we measure.

### 5.1 Runs fixed by EXPERIMENTS.md Amendments 1 and 2 (Jobs G and H, 2026-12-11; one seed each, pipeline preconditions, not experiment results)

Raw: `results/t4_amend2_job_g.json`, `results/t4_amend2_job_h_fallback.json`. One Tesla T4 per run, fp16 AMP, no non-finite loss, loss scale never below 8192. Final evaluation on fresh held-out sequences.

| run | model, batch, lr | steps | eval sequences | eval loss | token acc | chance (loss / acc) |
|---|---|---|---|---|---|---|
| E1 precondition | transformer, 8, 2e-4 | 50,000 | 1000 | 2.701 | 0.073 | 2.708 / 0.067 |
| E1 precondition | transformer, 8, 1e-3 | 50,000 | 1000 | 2.707 | 0.071 | 2.708 / 0.067 |
| E1 fallback (Amendment 2b) | transformer, **64**, 2e-4, seed 1 | 50,000 | 1024 | 0.000 (2.6e-8) | **1.000** | 2.708 / 0.067 |
| E2b pilot | Mamba (kernel), 16, 1e-3 | 20,000 | 256 (4,096 target tokens) | 2.154 | 0.247 (seq acc 0.000) | 2.639 / 0.071 |

The batch-8 transformer sat at the chance loss (ln 15 = 2.708) for all 50,000 steps at both learning rates. At batch 64 the same transformer (same code, lr 2e-4) stayed at chance until about step 7,500
and solved the task by step 10,000 (evaluations every 2,500 steps: 0.08 at 7.5k, 1.00 at 10k). So the transformer baseline works, and what batch 8 lacks is signal per step (8 supervised tokens per step), as Amendment 2b assumed.
Mamba reached 1.00 at batch 8 in under 3,000 steps in the learnability check (Job F), so at batch 8 the two models are not on equal footing; this is a property of how the training signal is used, not shown to be a property of the architectures.
The E2b pilot left chance (0.247 against 0.071) and was still improving slowly (0.21 at 8k, 0.24 at 16k, 0.25 at 20k), but sequence accuracy is 0 (all 16 tokens right never happens), far from the 0.9 of claim C2.

## 7. E1 and E2a results (Job I, one Kaggle session, 2 x T4; EXPERIMENTS.md Amendment 3)

**Read this first: 6 of the 9 Mamba runs failed numerically, so these results do not test C1 or C2.** The criteria below are applied to the numbers exactly as the rule is written, and their literal outputs are given (C1 "against", C2 "not resolved"), but a failed run measures the failure and not the model. No transformer run failed numerically.
The health rule (`scripts/run_health.py`, tested in `tests/test_run_health.py`): a run is numerically failed if its parameters are non-finite at the end or its fp16 loss scale fell below 1 at any logged point (healthy runs start at 65536 and only grow or dip a little).
The five failures noted when the results were first read: E1 lr 2e-4 seed 2, E1 lr 1e-3 seeds 1 and 2 ended with NaN weights; E2a seeds 0 and 2 had the loss scale collapse to 9.3e-10 and 2.2e-16, so the scaled fp16 gradients underflow and updates stop (derived from the scale values; not measured separately). The sixth, flagged by the rule as written, is E1 lr 2e-4 seed 0: its scale fell from 2048 to 1.2e-7 between steps 46,200 and 50,000 (about 30 skipped steps), its parameters stayed finite and it solved the task. So the rule is stricter than "did the model end up usable", on purpose.

Setup as fixed in Amendment 3: 3 seeds (0, 1, 2), batch 64 for both models, fp16 AMP, `kernel` scan for Mamba. E1: 50,000 steps at lr 2e-4 and at 1e-3, then accuracy at seven lengths on 1,024 sequences (1,008 at L=16384; same for both models). E2a: Selective Copying L=512, 40,000 steps, lr 1e-3, 1,024 evaluation sequences.
All 18 runs exited with code 0. Raw data: `results/e1_e2a_runs/` (config, metrics, summary, lengths per run), `results/t4_job_i_e1_e2a_job.json`, `results/e1_e2a_analysis.json`, `results/e1_e2a_health.json`, `results/e1_e2a_tables.md`; plots `results/e1_accuracy_vs_length.png`, `results/e1_training_curves.png`, `results/e2a_training_curves.png`.
Intervals are 95% t-intervals over 3 seeds (df = 2, factor 4.303). They are very wide and can extend outside [0, 1].
GPU time (script timers, both lanes summed): 13,313 s = 3.70 GPU-h, wall time 6,732 s. The estimate was 3.7 GPU-h; the 4.2 GPU-h stop rule did not trigger. A naming mismatch in the job's own bookkeeping (queue names `lr2e-4`, run directories `lr0.0002`) made its `not_run` list and its skip check wrong; it did not change what ran (all 18 directories hold a `summary.json`), but the in-job budget projection therefore never used a measured/estimated ratio.

### 7.1 Training health, run by run

E1: training loss exactly 0.0 (fp32 cross-entropy underflows once the logit margin is large) and gradient norm below 1e-6 for thousands of steps preceded every collapse.
In the three NaN runs every parameter and every Adam state is NaN at the end. Adam's step counter stopped at 31,948 (E1 lr 2e-4 s2), 5,529 (lr 1e-3 s1) and 19,523 (lr 1e-3 s2) of 50,000. Two of them had solved L=256 (accuracy 1.00 at step 15,000) before that; so the accuracy of about 0.06 at the end is the argmax of NaN logits (token 0), not a measurement of a trained model. E2a seed 2 also had a loss above chance (3.49, chance ln 14 = 2.64); E2a seed 0 sat at the chance plateau (2.667) for all 40,000 steps. The per-run table is in 7.2.
The cause of the first overflow is identified in **section 8** (the fp16 product `y * silu(z)` in layer 1 exceeded 65,504 in one element); how the weights then became NaN was not observed. A CPU probe of the PyTorch scan backends (fp32 and fp64, 240 combinations of delta, A and x scale with zero, tiny and unit output gradients) gave finite gradients everywhere, so that probe does not point at the scan formulas; the GPU kernel was not probed that way.
E2a Mamba seed 1 and E1 Mamba lr 2e-4 seed 1 and lr 1e-3 seed 0 are the three Mamba runs that passed the health rule.

### 7.2 Tables

**Numerical health comes first: 6 of 9 Mamba runs failed numerically** (rule in `scripts/run_health.py`: non-finite parameters at the end, or the fp16 loss scale below 1 at any logged point). The verdicts below are the literal outputs of the criteria (C1 against, C2 not resolved). Runs that failed numerically do not test C1 or C2, because what they measure is the failure, not the model's ability; no transformer run failed. The cause is under diagnosis (REPORT section 7.1).

#### Numerical health per run

| run | numerically failed | why | min loss scale | first logged step with scale < 1 | final eval seq acc |
|---|---|---|---|---|---|
| e1_mamba_lr0.0002_s0 | **yes** | loss scale fell to 1.2e-07 | 1.2e-07 | 47700 | 1.000 |
| e1_mamba_lr0.0002_s1 | no | - | 3.3e+04 | - | 1.000 |
| e1_mamba_lr0.0002_s2 | **yes** | non-finite parameters; loss scale fell to 0 | 0 | 29100 | 0.064 |
| e1_mamba_lr0.001_s0 | no | - | 2e+03 | - | 1.000 |
| e1_mamba_lr0.001_s1 | **yes** | non-finite parameters; loss scale fell to 0 | 0 | 5500 | 0.053 |
| e1_mamba_lr0.001_s2 | **yes** | non-finite parameters; loss scale fell to 0 | 0 | 19600 | 0.064 |
| e1_transformer_lr0.0002_s0 | no | - | 8.2e+03 | - | 0.969 |
| e1_transformer_lr0.0002_s1 | no | - | 4.1e+03 | - | 1.000 |
| e1_transformer_lr0.0002_s2 | no | - | 4.1e+03 | - | 1.000 |
| e1_transformer_lr0.001_s0 | no | - | 4.1e+03 | - | 0.975 |
| e1_transformer_lr0.001_s1 | no | - | 6.6e+04 | - | 0.082 |
| e1_transformer_lr0.001_s2 | no | - | 6.6e+04 | - | 0.090 |
| e2a_mamba_lr0.001_s0 | **yes** | loss scale fell to 9.3e-10 | 9.3e-10 | 6000 | 0.000 |
| e2a_mamba_lr0.001_s1 | no | - | 64 | - | 1.000 |
| e2a_mamba_lr0.001_s2 | **yes** | loss scale fell to 2.2e-16 | 2.2e-16 | 7100 | 0.000 |
| e2a_transformer_lr0.001_s0 | no | - | 1.3e+02 | - | 0.993 |
| e2a_transformer_lr0.001_s1 | no | - | 5.1e+02 | - | 0.971 |
| e2a_transformer_lr0.001_s2 | no | - | 1.3e+02 | - | 0.982 |

#### E1 accuracy by evaluation length, mean +- half-width (per-seed values 0 / 1 / 2 below each mean)

| model, lr | L=256 | L=512 | L=1024 | L=2048 | L=4096 | L=8192 | L=16384 |
|---|---|---|---|---|---|---|---|
| mamba, 0.0002 (better lr) | 0.688 +- 1.342 | 0.691 +- 1.326 | 0.684 +- 1.345 | 0.656 +- 1.305 | 0.605 +- 1.155 | 0.472 +- 1.013 | 0.397 +- 0.949 |
| per seed | 1.000 / 1.000 / 0.064 | 0.999 / 0.999 / 0.074 | 0.998 / 0.994 / 0.059 | 0.996 / 0.921 / 0.051 | 0.957 / 0.780 / 0.078 | 0.878 / 0.475 / 0.062 | 0.816 / 0.307 / 0.068 |
| mamba, 0.001 | 0.372 +- 1.350 | 0.382 +- 1.329 | 0.370 +- 1.291 | 0.238 +- 0.791 | 0.222 +- 0.662 | 0.179 +- 0.484 | 0.159 +- 0.362 |
| per seed | 1.000 / 0.053 / 0.064 | 1.000 / 0.072 / 0.074 | 0.970 / 0.081 / 0.059 | 0.605 / 0.058 / 0.051 | 0.529 / 0.059 / 0.078 | 0.404 / 0.071 / 0.062 | 0.327 / 0.082 / 0.068 |
| transformer, 0.0002 (better lr) | 0.990 +- 0.045 | 0.820 +- 0.326 | 0.426 +- 0.909 | 0.105 +- 0.164 | 0.063 +- 0.020 | 0.067 +- 0.001 | 0.078 +- 0.032 |
| per seed | 0.969 / 1.000 / 1.000 | 0.972 / 0.738 / 0.751 | 0.840 / 0.293 / 0.146 | 0.182 / 0.072 / 0.062 | 0.071 / 0.056 / 0.062 | 0.066 / 0.067 / 0.067 | 0.079 / 0.064 / 0.090 |
| transformer, 0.001 | 0.382 +- 1.275 | 0.369 +- 1.254 | 0.257 +- 0.763 | 0.121 +- 0.204 | 0.076 +- 0.027 | 0.074 +- 0.040 | 0.068 +- 0.016 |
| per seed | 0.975 / 0.082 / 0.090 | 0.952 / 0.080 / 0.075 | 0.611 / 0.077 / 0.081 | 0.216 / 0.077 / 0.070 | 0.083 / 0.082 / 0.063 | 0.059 / 0.072 / 0.091 | 0.062 / 0.075 / 0.067 |

#### E1 seed-paired difference, Mamba (lr 0.0002) minus transformer (lr 0.0002), accuracy

| L | mean difference | +- half-width | reading |
|---|---|---|---|
| 256 | -0.301 | 1.365 | not resolved (interval includes 0) |
| 512 | -0.130 | 1.212 | not resolved (interval includes 0) |
| 1024 | +0.257 | 1.002 | not resolved (interval includes 0) |
| 2048 | +0.550 | 1.210 | not resolved (interval includes 0) |
| 4096 | +0.542 | 1.149 | not resolved (interval includes 0) |
| 8192 | +0.405 | 1.014 | not resolved (interval includes 0) |
| 16384 | +0.319 | 0.957 | not resolved (interval includes 0) |

#### E2a selective copying L=512, 40,000 steps, sequence accuracy on 1,024 sequences (lr 1e-3)

| model | seed 0 | seed 1 | seed 2 | mean +- half-width |
|---|---|---|---|---|
| mamba | 0.000 | 1.000 | 0.000 | 0.333 +- 1.434 |
| transformer | 0.993 | 0.971 | 0.982 | 0.982 +- 0.028 |

Mamba runs in these tables that failed numerically: e1_mamba_lr0.0002_s0, e1_mamba_lr0.0002_s2, e1_mamba_lr0.001_s1, e1_mamba_lr0.001_s2, e2a_mamba_lr0.001_s0, e2a_mamba_lr0.001_s2.

Exploratory paired difference (Mamba minus transformer): -0.649 +- 1.459, not resolved (interval includes 0).

### 7.3 What each criterion gave, literally, and what it is worth

- **C1 (E1, length generalisation, Mamba at its better lr 2e-4 against the transformer at its better lr 2e-4): the rule's output is "against".** Mamba accuracy at L=4096 is 0.957, 0.780, 0.078 for seeds 0, 1, 2 (not all at least 0.9). The paired difference at L=4096 is +0.542 +- 1.149, which includes 0 (not resolved). **This output is not a test of C1:** of these three Mamba runs, seed 2 ended with NaN weights and seed 0 is flagged by the scale rule; only seed 1 (0.780) passed the health rule, so the verdict rests on numerical failures. Nothing can be said about Mamba's length generalisation from it.
- **Better lr:** the rule picks 2e-4 for both models (Mamba mean 0.688 against 0.372 at L=256, transformer 0.990 against 0.382). The Mamba comparison is dominated by the failed runs.
- **C2 (E2a only): the rule's output is "not resolved at this budget".** Default Mamba sequence accuracy is 0.000, 1.000, 0.000 (mean 0.333 +- 1.434); the necessary condition (at least 0.9 in all three seeds) is not met. Seeds 0 and 2 are the two E2a runs that failed numerically (loss scale collapse), so **they do not test C2**; the only healthy E2a Mamba run, seed 1, solved the task (1.000). C2 itself (are the delta/B/C selections necessary) needs the all-fixed arm (E3) and was never tested.
- **E2a Mamba against transformer (exploratory, not a criterion):** transformer 0.993, 0.971, 0.982; paired difference Mamba minus transformer -0.649 +- 1.459, not resolved; confounded by the same failures.
- **Transformer at L=256, E1:** solved in every seed at lr 2e-4 (0.969, 1.000, 1.000); at lr 1e-3 two of three seeds stayed at chance with no numerical failure. Mamba solved L=256 in two of three seeds at lr 2e-4, the third being a NaN run.
- **Unconfirmed observation, not a result:** among the two Mamba runs at lr 2e-4 that kept finite weights (seeds 0 and 1), accuracy at L=4096 was 0.957 and 0.780, against 0.056 to 0.071 for the three transformer seeds. Seed 0 is itself flagged by the scale rule and there are only two seeds, so this is a pointer for the repeat runs and not evidence. It does not appear in the README for that reason.

### 7.4 What was not tested

One machine type (T4), one Triton version, seeds 0 to 2 only, one training length (256), one lr grid of two values. Warmup + cosine schedule, not the paper's constant lr (recorded in Amendment 3). The numerical failures were not diagnosed when this section was written, so whether they depend on this repo's kernel, on fp16 AMP, or on the hyper-parameters was open; the same task at fp32 was not run.

## 9. Amendment 4: the 9 Mamba runs repeated with the B14 fix (Job J, 2026-12-15)

Not yet reviewed by the user when written. Setup as fixed in EXPERIMENTS.md Amendment 4 (b to g): the 9 Mamba runs of E1 (lr 2e-4 and 1e-3, seeds 0 to 2) and E2a (seeds 0 to 2) with the fixed mixer (`MambaMixer._gated_out`), `train()` with the stop rule at a loss scale below 1 and the headroom log; the 12 Job I transformer runs are reused. Code of the job: `main` at `eebfb42` (the README edits made after the push do not touch code). Raw data: `results/e1_e2a_rerun_runs/` (config, metrics with headroom rows, summary, lengths per run), `results/t4_job_j_rerun.json`, `results/e1_e2a_rerun_analysis.json`, tables `results/e1_e2a_rerun_tables.md` (by `scripts/analyze_rerun.py`).
GPU time (script timers, both lanes summed): **8,114.1 s = 2.25 GPU-h** (estimate 2.3, approved up to 2.6; the cap was never close), session wall time 4,645.6 s. Per run: E1 761 to 772 s, E2a 1,166 to 1,189 s; the 9 runs of Job I took 7,272 s, so the fix cost 1.116 in this job (measured step-time ratios: 1.12 at the E1 shape and 1.18 at the E5 shape). Order and gate (Amendment 4c): the first two runs, E1 lr 1e-3 seed 1 and E2a seed 0, passed the health rule, so the other 7 ran.

### 9.1 Numerical health: every Mamba run stayed healthy

**0 of 9 Mamba runs failed numerically (Job I: 6 of 9).** No run was stopped by the new stop rule (it never fired); the lowest loss scale of any run was 64 (E2a seeds 0 and 1); all parameters were finite at the end; 9 of 9 runs have an evaluation sequence accuracy of 1.000 at L=256 (E1) or L=512 (E2a).
Per-run health and fp16 headroom are in the first table of `results/e1_e2a_rerun_tables.md`. Headroom (largest |value| as a fraction of 65,504, probed every 500 steps, so a maximum between probes is not seen): **no run was flagged**; the largest **fp16** tensor in any run was the logits, at 0.067 (E1 lr 1e-3 seed 1), all other fp16 tensors (`in_proj`, `conv1d`, `x_proj` outputs) below that.
The **fp32** tensors tell something the old code would have felt: the input of `out_proj` (the gated product `y * silu(z)`, the tensor that overflowed in B14) reached **1.554** times the fp16 maximum in E1 lr 1e-3 seed 2 (step 28,501) and 0.677 in E2a seed 0 (step 12,001); the other seven runs stayed below 0.3 (the largest, 0.283, is the scan output of E1 lr 1e-3 seed 1). So in one of nine healthy runs the gated product exceeded what fp16 can hold, and was held without error only because it is now fp32. This is the mechanism of B14 seen again, not a re-run of the old code: whether the old code would have failed in that run at that step is not shown (a non-finite step is skipped, and 3 Job I runs show what repeated skips lead to).

### 9.2 C1 and C2, applied exactly as written (Amendment 3 criteria, Amendment 4 rule a)

All three seeds of every Mamba cell and of every transformer cell are healthy, so the health gate does not apply and the literal output is the reading.
- **C1 (E1 length generalisation): against.** Better lr by the Amendment 3 rule: both Mamba lrs have accuracy 1.000 at L=256 (means differ by less than 0.01), so the lower mean loss at L=256 decides: 1e-3 (1.4e-8 against 2.9e-8; both are rounding-level, so the choice is arbitrary but it is what the rule says). Mamba at lr 1e-3, accuracy at L=4096 per seed: **0.473, 0.935, 0.793**. The criterion needs all three at or above 0.9 and they are not: "against". The paired difference to the transformer at its better lr (2e-4; per seed 0.071, 0.056, 0.062) is **+0.671 +- 0.607** (95% t-interval, df = 2, above 0), so Mamba is better than this transformer at that length, but the "for" side needs both conditions. At the other lr (2e-4, 0.714, 0.821, 0.902) the criterion would also give "against" (two seeds below 0.9). Mamba solved L=256 in all 6 runs (accuracy 1.000) and the transformer at lr 2e-4 in 3 of 3 (0.969, 1.000, 1.000), at lr 1e-3 in 1 of 3.
  Reading: this is the pre-registered outcome of the rule, with healthy runs, and it is not a failure of the experiment. What it says: with 50,000 steps at L=256, Mamba extrapolates to L=4096 well above the transformer (a resolved paired difference) but not reliably above 0.9, and the seed spread is large (0.473 to 0.935). The plot is `results/e1_accuracy_vs_length_rerun.png` (script `scripts/plot_rerun.py`; both learning rates, every seed shown).
  Possible reasons for falling short of the paper's extrapolation, **all untested** (no run here varies any of them): (i) steps, 50,000 against the paper's 204,800 (the paper's count is confirmed in section 6); (ii) batch 64 against the paper's 8 (the transformer did not train at batch 8, Amendment 2b); (iii) 100-step warmup plus cosine decay to 10% against the paper's constant learning rate; (iv) model size, 2 layers and D=64 here, where the paper's Mamba is also D=64 but its attention baselines are D=128, so the comparison width differs too; (v) something specific to this implementation, which has not been excluded.
- **C2 (E2a, L=512): the necessary condition is met; C2 itself is not assessed.** Default Mamba sequence accuracy is 1.000, 1.000, 1.000 (all three at or above 0.9). C2 needs the all-fixed arm (E3), which was not run (Amendment 3b), so nothing is said about whether selection is necessary. Exploratory, with no criterion attached: Mamba minus transformer on E2a +0.018 +- 0.028 (transformer 0.993, 0.971, 0.982), not resolved.

### 9.3 What this does and does not show

- **The B14 fix and the new stop rule are followed by 0 of 9 failures against 6 of 9.** The same runs (config, seeds, data) were repeated; what changed is the fix, the stop rule (which never fired, so it cannot have prevented anything here) and the probe (read-only, tested to leave the weights bit-identical). The kernel's atomic additions make runs non-deterministic, and one failure in Job I came back as a healthy run in an earlier diagnosis (section 8.2), so this is strong evidence for the fix but not a proof; nine runs on one machine type, one Triton version, three seeds.
- **E2a**: the Job I failures (scale collapse, no observed overflow) were never diagnosed; the rerun is healthy 3 of 3, and one of these runs had its fp32 gated product at 0.677 of the fp16 limit. Consistent with the same mechanism; not shown that it is the same.
- The unconfirmed observation of section 7.3 (the two healthy lr 2e-4 seeds at L=4096) is superseded by the table above (0.714, 0.821, 0.902 for lr 2e-4).
- Not tested: other GPUs or Triton versions, the paper's step counts, E3 to E6.

## 10. Amendment 7: the all-fixed arm of C2 (Job L, 2026-12-15; result seen and accepted by the user)

Selective Copying L=512, 40,000 steps, Mamba with selective delta, B and C all off (learned constants per channel / state), everything else as the E2a runs of Job J; seeds 0, 1, 2; B14 fix, health rule and headroom log as in Job J. Raw data: `results/e3_allfixed_runs/`, `results/t4_job_l_allfixed.json`. GPU time 3,274.1 s = **0.91 GPU-h** (cap 1.2; wall 2,196.8 s).
**Health: 3 of 3 runs healthy** (minimum loss scale 1,024, 512, 1,024; parameters finite; no stop; no headroom flag, largest fp16 tensor 0.0012 of the limit).
Sequence accuracy on 1,024 evaluation sequences: all-fixed **0.000, 0.000, 0.000** (token accuracy 0.636, 0.600, 0.620); default Mamba (Job J) 1.000, 1.000, 1.000.
**C2 by the rule of Amendment 7b (written before any all-fixed data existed): default at 0.9 or above in all 3 seeds and all-fixed at 0.5 or below in all 3 seeds: "for".** Scope: one task (Selective Copying at L=512), one learning rate (1e-3), one step count (40,000), 3 seeds, one machine type; the all-fixed model does learn part of the task (token accuracy about 0.6) but completes no sequence. It does not say which of delta, B, C matters (that is C3, option A, not yet reported).

## 12. Amendment 7, part c: option A, the E3 ablation grid on induction heads (Job M, 2026-12-15)

Induction heads, train and test L=256, 25,000 steps, lr 1e-3, 10 Mamba variants x 3 seeds = 30 runs (Amendment 7, part c). **All 30 runs numerically healthy** (lowest loss scale 256; no stop; no headroom flag; largest fp16 tensor 0.046 of the limit). Variant configs were verified from the saved `config.json` and parameter counts (e.g. all-fixed 56,320, default 66,496). Raw data: `results/e3_optionA_runs/`, `results/t4_job_m_optionA.json`, `results/e3_optionA_analysis.json` (`scripts/analyze_e3.py`). GPU time 11,102.9 s = **3.08 GPU-h** (estimate 3.21, cap 3.6; wall 5,614.8 s).
Sequence accuracy on 1,024 sequences (= token accuracy here, one target per sequence), seeds 0, 1, 2:

| variant | criterion | sequence accuracy | paired difference to default (95% interval) |
|---|---|---|---|
| default | | 1.000, 1.000, 1.000 | |
| nodelta | C3 | 1.000, 1.000, 1.000 | 0.000 +- 0.000, not resolved |
| noB | C3 | 1.000, 1.000, 1.000 | 0.000 +- 0.000, not resolved |
| noC | C3 | 1.000, 1.000, 1.000 | 0.000 +- 0.000, not resolved |
| allfixed | C3, exploratory | 1.000, 1.000, 1.000 | 0.000 +- 0.000, not resolved |
| noconv | C4 | 0.930, 0.487, 0.916 | -0.222 +- 0.625, **not resolved** (lower in all 3 seeds) |
| zoh | C5 | 1.000, 1.000, 1.000 | 0.000 +- 0.000 |
| n1, n4, narrow | exploratory | 1.000 in all seeds | 0.000 +- 0.000 |

**Reading.** The task is at the ceiling: default and 8 of 9 variants have sequence accuracy 1.000 in all 3 seeds, so every interval has zero width and the rule of Amendment 7, part c ("an interval containing 0 is not resolved") gives **C3 (delta, B, C each): not resolved**. This says induction heads at L=256 and 25,000 steps do not tell the variants apart; it does **not** say delta, B and C do not matter: the all-fixed model, with all three fixed, also reaches 1.000 here, while on Selective Copying (section 10) it reached 0.000. The selectivity result depends on the task. **C4 (convolution): not resolved** (-0.222 +- 0.625), and without the convolution all three runs were below 1.000 (0.930, 0.487, 0.916). That direction is an observation only, not a finding: three seeds cannot resolve it, and no reading of C4 follows from it. **C5 (zoh against delta*B): the interval includes 0 and has zero width, so the rule's wording ("includes 0 and narrower than 0.05") is met literally, but it is uninformative: both forms sit at the ceiling, and a task that cannot separate the all-fixed model from the default cannot show that two discretisations differ.** "Narrower than 0.05" is not defined as half or full width in EXPERIMENTS.md; both are 0 here, so the ambiguity does not matter for this result. d_state 1, 4, narrow delta range: no difference at the ceiling (exploratory).
**Not tested:** other tasks or step counts for the ablations (E3 on Selective Copying other than the all-fixed arm, shorter training or longer sequences where the ceiling is not reached), other learning rates, other machines. The choice of lr, 25,000 steps and the "narrow" range were fixed in advance (Amendment 7, part c) and not tuned.

## 11. E4: MQAR-style associative recall, 24 runs (Job K, three launches; Amendments 6, 6b, 6c)

Task, models and settings as in Amendment 6 (L=256, 4/8/16/32 key-value pairs, Mamba and the matched transformer, seeds 0-2, 30,000 steps, lr 1e-3 for both, fp16 AMP, B14 fix). **All 24 runs finished and all 24 are numerically healthy** (health rule of Amendment 4a: parameters finite, loss scale never below 1; lowest loss scale 8,192 in the 20 runs of the last launch; no fp16 headroom flag, largest fp16 tensor 0.0014 of the limit). Raw data: `results/e4_runs/` (24 runs), `results/t4_job_k_launch1.json`, `results/t4_job_k_launch2.json`, `results/t4_job_k_relaunch3.json`, `results/e4_analysis.json` (`scripts/analyze_e4.py`). The 4 runs at 32 and 16 pairs, seed 0 were run in the earlier launches and reused (Amendment 6c).
Sequence accuracy on 1,024 evaluation sequences and token accuracy over the query positions, per seed (0, 1, 2):

| pairs | model | token accuracy | sequence accuracy |
|---|---|---|---|
| 4 | Mamba | 0.301, 0.297, 0.310 | 0.039, 0.046, 0.050 |
| 4 | transformer | 0.293, 0.303, **1.000** | 0.041, 0.057, **1.000** |
| 8 | Mamba | 0.218, 0.207, 0.213 | 0.000, 0.000, 0.000 |
| 8 | transformer | 0.220, 0.324, 0.210 | 0.000, 0.001, 0.000 |
| 16 | Mamba | 0.152, 0.146, 0.143 | 0.000 in all seeds |
| 16 | transformer | 0.153, 0.146, 0.146 | 0.000 in all seeds |
| 32 | Mamba | 0.108, 0.108, 0.115 | 0.000 in all seeds |
| 32 | transformer | 0.110, 0.108, 0.115 | 0.000 in all seeds |

Paired difference Mamba minus transformer (95% t-interval, df = 2), per pair count: **all four are "not resolved"** (intervals include 0). Token accuracy: 4 pairs -0.229 +- 0.992 (the one transformer seed at 1.000 produces the whole spread), 8 pairs -0.038 +- 0.169, 16 pairs -0.001 +- 0.004, 32 pairs -0.001 +- 0.003. Sequence accuracy: -0.321 +- 1.354, -0.0003 +- 0.0014, 0.000 +- 0.000, 0.000 +- 0.000.
**What this shows and does not show.** At lr 1e-3 and 30,000 steps neither model learned the task in 23 of 24 runs: accuracies are low and nearly equal across the two models, and they fall as the number of pairs rises. One run (transformer, 4 pairs, seed 2) solved it completely (1.000), and its two sibling seeds did not, so even there the outcome is a seed lottery. There is **no reading of C6** (Amendment 6 defines no composite verdict) and no evidence for or against Mamba's recall advantage: a task neither model solves cannot rank them. That the low level is a chance or frequency baseline was not checked; the likely causes (one lr for both models, 30,000 steps, no warmup/lr tuning on this task) are **untested**. Any claim about recall would need a version of E4 in which the models first learn the task, which is a new amendment and new GPU time.
**Cost.** GPU seconds by script timers: launch 1 1,191.8 s, launch 2 952.0 s, launch 3 12,020.0 s (wall 6,020.4 s), total **14,163.8 s = 3.93 GPU-h against the 3.9 GPU-h cap (14,040 s): 123.8 s (0.9%) over.** The budget rule projects with the measured per-run estimates (Mamba 595 s, transformer 476 s); the runs of this session were slower (Mamba 636-648 s, transformer 551-566 s in the first four), so the realised total passed the cap although every start was inside the projection. Reported as it happened.

## 19. E5: language-model parity at small scale (full run, overnight 2026-12-15; Amendments 5, 8, 9, 10)

**Status: read by the user on 2026-12-17.** TinyStories BPE-4096 (100M tokens), d=256, 4 layers, L=512, batch 32, 6,100 steps, 300-step warmup, cosine to 10%, weight decay 0.1, fp16 AMP, B14 fix, seeds 0 to 2 with data seed = run seed, **each model at the learning rate the pilots picked: Mamba 1e-2, transformer 3e-3** (Amendment 10; pilot table there and in `results/e5_pilot_pick.json`, `results/e5_pilot_runs/`). Parameters 2,800,896 (Mamba) and 2,812,160 (transformer). Validation loss = mean cross-entropy over 300 random windows (4,915,200 target tokens) at step 6,100. Raw data: `results/e5_runs/`, `results/t4_job_e5.json`, `results/e5_analysis.json` (`scripts/analyze_e5.py`).
**Health: all 6 runs healthy** (minimum loss scale 65,536 in every run, no stop, no headroom flag; largest fp16 tensor 0.0004 of the limit for Mamba, 0.001 for the transformer). Mamba at 1e-2 did not show the instability that Amendment 10 warned about.

| seed | Mamba val loss | transformer val loss | difference (Mamba minus transformer) | token accuracy (Mamba, transformer) |
|---|---|---|---|---|
| 0 | 1.7389 | 1.8087 | -0.0699 | 0.5725, 0.5615 |
| 1 | 1.7374 | 1.7989 | -0.0615 | 0.5729, 0.5636 |
| 2 | 1.7465 | 1.8022 | -0.0557 | 0.5712, 0.5627 |

**C7 as written:** the paired difference is **-0.0623 +- 0.0177** (95% t-interval, df = 2: from -0.0800 to -0.0446). The interval excludes 0, so the difference is **resolved, with Mamba's validation loss lower**; "parity" is claimed only if the whole interval lies within +-0.05 nats, and its lower end is at -0.080, so **parity is not claimed**.
**Conditions of the C7 reading.** One dataset (TinyStories, BPE-4096), one size (d=256, 4 layers, about 2.8M parameters, 6,100 steps at batch 32 x 512 tokens), and learning rates picked by one-seed 610-step pilots on a grid with steps of a factor 3 to 3.3. A finer, symmetric grid around both picks (Amendment 12, section 21) changed neither pick, so this reading stands; the transformer's 2e-3 missed the tie rule by 0.0003 nats.
**What this does not show.** The two models were tuned unequally well: each at the best of 5 learning rates in a one-seed 610-step pilot (Mamba's pick is 3.3 times the transformer's, short pilots favour high rates, steps of the grid are a factor 3 to 3.3), so a transformer at a better learning rate could close part of the 0.06 nats; this was not tried. One dataset, one size, 6,100 steps (about 100M tokens seen); nothing about larger scale or other data. The matched parameter counts differ by 0.4%.
**Cost.** 4,593.5 GPU-s = **1.28 GPU-h** (estimate 4,906 s = 1.36, cap 5,397 s = 1.50; wall 2,435.8 s on two T4s). Per run: Mamba 1,018.0, 880.5, 880.4 s (estimate 922), transformer 663.7, 575.6, 575.3 s (estimate 570); the first run of each model was the slow one (1,018.0 and 663.7 s).

## 20. Exploratory length evaluation of the Job M checkpoints (Amendment 11, overnight 2026-12-15)

**Status: exploratory. Decided after the L=256 ceiling of section 12 was seen (Amendment 11 says so before the run); it cannot settle C3, C4 or C5, which stay as read in section 12.** Read by the user on 2026-12-17. **The observation about selective delta is now a pre-registered hypothesis, C9 (Amendment 14):** default against no-delta at L=4096 on fresh seeds 3 to 7. It was tested in section 23 (reading "for"); nothing below counts toward it.
The 30 checkpoints of Job M (induction heads, trained at L=256 for 25,000 steps at lr 1e-3, 10 variants x 3 seeds) were evaluated at L = 256, 1024, 4096 and 16384 on at least 1,000 sequences per length (1,008 at 16,384), eval only, fp16 AMP, one T4 (`kaggle/job_len.py`, `results/t4_job_len.json`, `results/len_eval/`, `scripts/analyze_len.py`). All 30 loaded with finite parameters and finite losses at every length. **Check that the checkpoints loaded: the L=256 sequence accuracy of every one of the 30 models equals the value in Job M's `summary.json` exactly** (the evaluation uses the same sequences, not new ones as Amendment 11 assumed; the amendment's wording "equal only up to sampling error" was too cautious; erratum below Amendment 11, 2026-12-17). Cost: 198.5 GPU-s = 0.055 GPU-h (estimate 640 s, cap 704 s).

Sequence accuracy per seed (0, 1, 2), mean, and the seed-paired difference to the default with its 95% t-interval (df = 2); "not resolved" = interval includes 0:



### L = 256

| variant | seq acc seeds 0, 1, 2 | mean | difference to default (95% interval) |
|---|---|---|---|
| allfixed | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| default | 1.000, 1.000, 1.000 | 1.000 | - |
| n1 | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| n4 | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| narrow | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| noB | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| noC | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| noconv | 0.930, 0.487, 0.916 | 0.778 | -0.222 +- 0.625: not resolved (interval includes 0) |
| nodelta | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| zoh | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |

### L = 1024

| variant | seq acc seeds 0, 1, 2 | mean | difference to default (95% interval) |
|---|---|---|---|
| allfixed | 0.314, 0.415, 0.166 | 0.299 | -0.701 +- 0.312: first is smaller |
| default | 0.998, 1.000, 1.000 | 0.999 | - |
| n1 | 0.968, 1.000, 1.000 | 0.989 | -0.010 +- 0.043: not resolved (interval includes 0) |
| n4 | 1.000, 1.000, 0.997 | 0.999 | -0.000 +- 0.006: not resolved (interval includes 0) |
| narrow | 1.000, 1.000, 1.000 | 1.000 | +0.001 +- 0.003: not resolved (interval includes 0) |
| noB | 1.000, 1.000, 1.000 | 1.000 | +0.001 +- 0.003: not resolved (interval includes 0) |
| noC | 1.000, 1.000, 1.000 | 1.000 | +0.001 +- 0.003: not resolved (interval includes 0) |
| noconv | 0.941, 0.472, 0.928 | 0.780 | -0.219 +- 0.666: not resolved (interval includes 0) |
| nodelta | 0.893, 0.971, 0.345 | 0.736 | -0.263 +- 0.849: not resolved (interval includes 0) |
| zoh | 1.000, 1.000, 1.000 | 1.000 | +0.001 +- 0.003: not resolved (interval includes 0) |

### L = 4096

| variant | seq acc seeds 0, 1, 2 | mean | difference to default (95% interval) |
|---|---|---|---|
| allfixed | 0.129, 0.146, 0.088 | 0.121 | -0.763 +- 0.507: first is smaller |
| default | 0.658, 1.000, 0.994 | 0.884 | - |
| n1 | 0.229, 0.847, 1.000 | 0.692 | -0.192 +- 0.546: not resolved (interval includes 0) |
| n4 | 1.000, 1.000, 0.412 | 0.804 | -0.080 +- 1.160: not resolved (interval includes 0) |
| narrow | 0.518, 0.892, 0.495 | 0.635 | -0.249 +- 0.539: not resolved (interval includes 0) |
| noB | 1.000, 1.000, 1.000 | 1.000 | +0.116 +- 0.486: not resolved (interval includes 0) |
| noC | 0.886, 1.000, 1.000 | 0.962 | +0.078 +- 0.322: not resolved (interval includes 0) |
| noconv | 0.932, 0.454, 0.519 | 0.635 | -0.249 +- 1.128: not resolved (interval includes 0) |
| nodelta | 0.268, 0.332, 0.131 | 0.243 | -0.641 +- 0.590: first is smaller |
| zoh | 0.914, 0.972, 1.000 | 0.962 | +0.078 +- 0.385: not resolved (interval includes 0) |

### L = 16384

| variant | seq acc seeds 0, 1, 2 | mean | difference to default (95% interval) |
|---|---|---|---|
| allfixed | 0.080, 0.086, 0.070 | 0.079 | -0.471 +- 0.821: not resolved (interval includes 0) |
| default | 0.249, 0.910, 0.490 | 0.550 | - |
| n1 | 0.079, 0.429, 0.818 | 0.442 | -0.107 +- 1.014: not resolved (interval includes 0) |
| n4 | 0.977, 0.855, 0.150 | 0.661 | +0.111 +- 1.374: not resolved (interval includes 0) |
| narrow | 0.167, 0.406, 0.198 | 0.257 | -0.293 +- 0.524: not resolved (interval includes 0) |
| noB | 1.000, 0.845, 0.798 | 0.881 | +0.331 +- 1.014: not resolved (interval includes 0) |
| noC | 0.280, 1.000, 1.000 | 0.760 | +0.210 +- 0.649: not resolved (interval includes 0) |
| noconv | 0.906, 0.445, 0.203 | 0.518 | -0.031 +- 1.497: not resolved (interval includes 0) |
| nodelta | 0.095, 0.151, 0.084 | 0.110 | -0.439 +- 0.755: not resolved (interval includes 0) |
| zoh | 0.493, 0.500, 0.816 | 0.603 | +0.054 +- 1.002: not resolved (interval includes 0) |

**What can be said.** Beyond the training length the ceiling disappears and the default itself is uneven across seeds (L=16384: 0.249 / 0.910 / 0.490). The all-fixed model is clearly lower at L=1024 (-0.701 +- 0.312) and L=4096 (-0.763 +- 0.507), and so is the variant without selective delta at L=4096 (-0.641 +- 0.590); neither is resolved at L=16384 (both sit near 0.1 against a default mean of 0.55, but the default's spread is large). Dropping selective B or selective C does not lower the mean accuracy at 1024, 4096 or 16384 (all intervals include 0; the means are at or above the default's). The no-convolution models are not worse because of length: they are at 0.93, 0.49, 0.92 already at L=256 (section 12), and seeds 0 and 1 hold their accuracy up to 16384.
**What cannot be said.** This is an observation, not a test. Ten variants and four lengths were compared with no multiplicity correction (a few intervals excluding 0 are expected by chance), with 3 seeds; the evaluation was chosen after the L=256 results were seen; and the ablated models differ in parameter count. A statement such as "selective delta, not B or C, carries length generalisation on this task" would be a hypothesis to pre-register and test with more seeds; it is not a finding here.

## 21. Amendment 12: symmetric refinement of the E5 learning rates (job e5r, 2026-12-17)

**Status: written before the user had read it; read by the user before it was pushed (2026-12-18).** Written after C7 was seen, at the user's request, to test how much C7 depends on the pilot-picked rates. Four new 610-step pilot runs, seed 0, everything else as the pilots of Amendments 5 and 8 (`kaggle/job_e5p.py`, `results/t4_job_e5r.json`, `results/e5_pilot_runs_a12/`; rule applied by `scripts/pick_e5_lr.py` to the union with the 10 earlier pilot runs: `results/e5_pilot_a12_pick.json`). All 4 runs healthy (minimum loss scale 65,536, no stop, no headroom flag; largest fp16 tensor at most 0.0033 of the limit; Mamba's fp32 gated product at 2e-2 reached 0.11 of the fp16 limit).

Final validation loss (nats/token, the same 100 windows); new points in bold:

| lr | 3e-4 | 1e-3 | 2e-3 | 3e-3 | 5e-3 | 1e-2 | 2e-2 | 3e-2 |
|---|---|---|---|---|---|---|---|---|
| Mamba | 3.2234 | 2.6343 | - | 2.3449 | **2.2578** | 2.1946 (pick) | **2.2176** | 2.6149 |
| transformer | 3.2265 | 2.6350 | **2.5165** | 2.5062 (pick) | **3.0115** | 3.5898 | - | 4.1976 |

**Reading, as Amendment 12 fixed it: neither pick changes** (Mamba 1e-2, transformer 3e-3), so nothing was rerun and **the C7 reading of section 19 stands** (there is no second reading). The transformer's 2e-3 is 0.0103 nats above its pick, **just outside the 0.01-nat tie rule** (a tie would have moved the pick to 2e-3, the lower rate, and triggered a rerun); its 5e-3 is 0.51 nats worse, so its optimum lies between about 2e-3 and 3e-3 at 610 steps. Mamba's neighbours are 0.023 (2e-2) and 0.063 (5e-3) above its pick.
**What this does not show.** The comparison mixes runs from three sessions; run-to-run variation of one configuration across sessions was not measured, and differences of about 0.01 nats are within what it could be. It is still one seed at 610 steps with a 30-step warmup; the optimum for 6,100 steps may differ for either model. The two models are still each at the best of a one-seed pilot, which is not the same as being equally well tuned.
**Cost.** 424.2 GPU-s = **0.12 GPU-h** (estimate 725 s, cap 720 s); the first Mamba run took 227.2 s against 85.9 s for the second (first-use overhead about 141 s).

## 22. Amendment 13: E4 diagnostic pilot, a setup in which the transformer learns MQAR (job n, 2026-12-17)

**Status: written before the user had read it; read by the user before it was pushed (2026-12-18). Not a test of C6; these runs are never used in a C6 reading.** The MQAR-style task and training of Amendment 6a, with 4 and 8 pairs, both models, lr in {3e-4, 1e-3, 3e-3}, seed 3, **6,000 steps** (a fifth of E4's; Amendment 13a explains why). 12 runs, two T4 lanes (`kaggle/job_e3.py` part `mqar`, `results/t4_job_n.json`, `results/e4_pilot_a13_runs/`; rule applied by `scripts/analyze_mqar_pilot.py`: `results/mqar_pilot_a13_analysis.json`, `results/mqar_pilot_a13_tables.md`). **All 12 runs healthy** (lowest loss scale 2,048, in Mamba at 8 pairs and 3e-3; no stop; no headroom flag; largest fp16 tensor at most 0.0006 of the limit).

| model | pairs | 3e-4 | 1e-3 | 3e-3 |
|---|---|---|---|---|
| transformer | 4 | 0.048 (0.286) | 0.052 (0.296) | 0.048 (0.305) |
| transformer | 8 | 0.000 (0.216) | 0.000 (0.218) | 0.000 (0.219) |
| Mamba | 4 | 0.036 (0.294) | 0.039 (0.309) | 0.032 (0.302) |
| Mamba | 8 | 0.000 (0.214) | 0.000 (0.223) | 0.000 (0.200) |

Sequence accuracy (token accuracy over the query positions in brackets), 1,024 held-out sequences per run.
**Reading, as Amendment 13b fixed it: "report and stop".** The transformer's best sequence accuracy at 4 pairs is 0.052, far below 0.9, so no E4 redo is drafted. Every run sits on the same plateau as 23 of the 24 E4 runs (token accuracy about 0.3 at 4 pairs and 0.2 at 8), at every learning rate tried.
**What this does not show.** One seed, and 6,000 steps with the cosine schedule compressed to them. The one E4 run that learned (seed 2, 30,000-step schedule) left the plateau at about step 1,400, so a schedule effect cannot be excluded, nor can a seed effect (1 of 3 seeds learned in E4). Learning rate alone, within 3e-4 to 3e-3, did not get either model off the plateau at seed 3. Untested: other seeds, longer runs, a larger model, other task formats (for example queries at every pair, as in Zoology).
**Cost.** 1,364.8 GPU-s = **0.38 GPU-h** (estimate 1,780 s, cap 1,958 s; wall 738.7 s on two T4s). Per run: Mamba 119.3 to 137.2 s (estimate 147), transformer 98.5 to 109.0 s (estimate 133).

## 23. Amendment 14: the pre-registered test of the delta hypothesis, C9 (job o, 2026-12-17)

**Status: written before the user had read it; read by the user before it was pushed (2026-12-18).** C9 and its rule were committed and pushed before any run (EXPERIMENTS.md Amendment 14). Induction heads trained exactly as option A (L=256, 25,000 steps, lr 1e-3), Mamba default and no-delta, **fresh seeds 3 to 7**, then evaluated at L = 256, 1024, 4096 and 16384 (at least 1,000 sequences per length, the run seed's eval split, fp16 AMP). 10 runs, two T4 lanes (`kaggle/job_e3.py` part `c9`, `results/t4_job_o.json`, `results/c9_runs/`; `scripts/analyze_c9.py`: `results/c9_analysis.json`, `results/c9_tables.md`). The all-fixed arm was dropped on cost before the run (Amendment 14b).
**Health: all 10 runs healthy** (gate passed; lowest loss scale 1,024; no stop; no headroom flag; parameters finite, checked in the job from the checkpoints, which are not committed, so the committed analysis shows them as unknown; largest fp16 tensor at most 0.053 of the limit).

| L | default seq acc (seeds 3 to 7) | no-delta seq acc | default minus no-delta (95% t-interval, df = 4) | reading |
|---|---|---|---|---|
| 256 (secondary) | 1.000, 1.000, 1.000, 1.000, 1.000 | 1.000, 1.000, 1.000, 1.000, 1.000 | +0.000 +- 0.000 | not resolved |
| 1024 (secondary) | 0.961, 0.872, 1.000, 1.000, 1.000 | 0.776, 0.849, 0.713, 0.800, 0.159 | +0.307 +- 0.389 | not resolved |
| **4096 (C9)** | 0.479, 0.340, 0.903, 0.758, 1.000 | 0.251, 0.277, 0.225, 0.244, 0.111 | **+0.474 +- 0.414 (+0.060 to +0.889)** | **for** |
| 16384 (secondary) | 0.240, 0.128, 0.676, 0.349, 0.981 | 0.125, 0.107, 0.110, 0.108, 0.079 | +0.369 +- 0.450 | not resolved |

**C9 as written: "for".** At L=4096 the default was higher than no-delta in all 5 seeds, and the 95% interval of the paired difference lies entirely above 0. **Its lower end is +0.060, close to 0**, because the default itself varies strongly between seeds (0.340 to 1.000). The secondary lengths point the same way (higher in 5 of 5 seeds at 1024 and at 16384), but their intervals include 0; they do not count toward C9 and are not resolved.
**Scope and what this does not show.** One task (induction heads, vocabulary 16), one training length (256), one learning rate (1e-3), one model size (d=64, 2 layers), 5 seeds, one GPU type. No-delta has fewer parameters (64,448 against 66,496), so the comparison removes the input-dependent delta and its projection together. It says that selective delta helps length generalisation here; it does not say why, and the exploratory result for selective B and C (section 20) was not tested. The size of the effect is uncertain: the exploratory estimate (+0.641, seeds 0 to 2) lies inside this interval, but this interval is wide.
**Cost.** 3,898.0 GPU-s = **1.08 GPU-h** (estimate 4,005 s, cap 4,406 s; wall 1,961 s on two T4s). Per run: default 389.9 to 399.6 s, no-delta 373.3 to 395.4 s (estimates 398 and 383, including the length evaluation).

## 24. Amendment 15: E1 Mamba at three times the steps (job q, 2026-12-18; exploratory)

**Status: written before the user had read it; read by the user before it was pushed (2026-12-18). Exploratory: decided after C1's result and unable to change C1's reading** (EXPERIMENTS.md Amendment 15, committed and pushed before the run). E1 Mamba exactly as Job J (L=256, batch 64, lr 1e-3, the rate C1's rule picked, seeds 0 to 2) but **150,000 steps** instead of 50,000, then the same length evaluation. Question fixed in advance: does every seed reach sequence accuracy 0.9 or above at L=4096? Raw runs `results/e1_long_a15_runs/`, job record `results/t4_job_q.json`, table by `scripts/analyze_e1_long.py` (`results/e1_long_a15_analysis.json`, `_tables.md`).

**Health: all 3 runs healthy** (lowest loss scale 1,024; no stop; no headroom flag; parameters finite; largest fp16 tensor at most 0.071 of the limit, the logits). Each run ends at training loss 0.0 and sequence accuracy 1.000 at L=256.

| L | 150,000 steps (seeds 0, 1, 2) | 50,000 steps (Job J) | 150k minus 50k (95% interval) |
|---|---|---|---|
| 256 | 1.000, 1.000, 1.000 | 1.000, 1.000, 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| 512 | 1.000, 1.000, 1.000 | 1.000, 1.000, 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| 1024 | 1.000, 1.000, 0.986 | 0.979, 1.000, 1.000 | +0.002 +- 0.043: not resolved (interval includes 0) |
| 2048 | 0.839, 1.000, 0.800 | 0.745, 0.973, 0.987 | -0.022 +- 0.365: not resolved (interval includes 0) |
| 4096 | 0.612, 1.000, 0.419 | 0.473, 0.935, 0.793 | -0.056 +- 0.690: not resolved (interval includes 0) |
| 8192 | 0.398, 0.994, 0.205 | 0.261, 0.888, 0.513 | -0.021 +- 0.618: not resolved (interval includes 0) |
| 16384 | 0.280, 0.944, 0.129 | 0.143, 0.878, 0.272 | +0.020 +- 0.362: not resolved (interval includes 0) |

All seeds at sequence accuracy >= 0.9 at L=4096 after 150,000 steps: **no**

**Answer: no.** After 150,000 steps one seed is at 1.000 at L=4096 and two are not (0.612, 0.419). Against the same seeds at 50,000 steps, two seeds rose (0.473 to 0.612, 0.935 to 1.000) and one fell (0.793 to 0.419); no paired difference at any length is resolved. Within this setup, three times the steps does not close the gap to the criterion, and longer training of a model already at 1.000 on its training length moves extrapolation in either direction by seed. **What it does not show:** the other differences from the paper's setup (constant learning rate, batch 8, model details) are untested. In sequences seen, step count was never the gap: the paper's 204,800 steps at batch 8 are 1.6M sequences, Job J's 50,000 at batch 64 are 3.2M and these runs 9.6M; 3 seeds; one GPU type. C1 stays **against**, as written.

**Cost.** 6,840.0 GPU-s = **1.90 GPU-h** (estimate 6,940 s, cap 7,634 s; wall 4,533 s on two T4s, runs 2,240.6 to 2,315.8 s against 2,280 s estimated).

## 25. Amendment 16: kernel launch parameters tuned on the T4 (job p, 2026-12-18)

**Status: written before the user had read it; read by the user before it was pushed (2026-12-18).** Rule committed and pushed before the run (EXPERIMENTS.md Amendment 16). Sweep of channels per program BD in {8, 16, 32, 64} and warps at a 16-wide state in {1, 2, 4, 8}, plus the old default (BD 16, 1 warp at n=16): forward plus backward of the scan alone, at the E1 shape (b 64, l 256, d 128, n 16) and the E5 shape (b 32, l 512, d 512, n 16), x in fp16, median of 30 calls after 3 warm-up calls (`scripts/tune_kernel.py`, `results/t4_job_p_sweep.json`).

| config | E1 ms (min to max) | E5 ms (min to max) |
|---|---|---|
| old default (16, 1 warp) | 3.14 (3.11 to 3.18) | 9.94 (9.10 to 10.02) |
| **64 x 4 (new default)** | **2.48 (2.34 to 2.60)** | **8.86 (8.74 to 9.00)** |
| 32 x 1 | 2.50 | 8.82 |
| 64 x 1 | 2.73 | 8.56 |

Candidates (at least 5% faster at both shapes, ordered by the geometric mean of the two time ratios): 64x4, 32x1, 16x1. Every configuration's outputs agreed with the old default's to at most 2e-7 relative difference. **64x4: 21% faster at E1, 11% at E5.** The full kernel test file with 64x4: first session 153 passed, 2 skipped; the second skip was the two-GPU test, hidden by the job's own `CUDA_VISIBLE_DEVICES=0` (operational note 16e); second session, both GPUs visible: **154 passed, 1 skipped** (the CPU error-path test, which skips on any GPU machine, as with the old default in job B). The default in `mamba/ssm_triton.py` is now BD 64 with 4 warps at n=16, scaled with the state width exactly as in the tested override (`tests/test_tune_kernel.py` checks that the two are identical).

**Which setting each job used.** Every job up to and including q (all of E1 to E5, C9 and Amendment 15) used the old rule: BD 16 and 1 warp at every state width used (n = 1, 4 or 16). Job p set the setting by environment variables (each sweep point its own; both test sessions BD 64, 4 warps). Jobs after p use the new default, BD 64 with 4 warps at n=16. To reproduce an earlier result with its own setting, set `MAMBA_KERNEL_BD=16` and `MAMBA_KERNEL_WARPS16=1` (identical to the old rule at n <= 16); `kaggle/README.md` lists this per job.

**What it does not show.** One T4, one Triton (3.6.0), two shapes, n=16 for the timings (the tests check correctness from n=1 to 256, not speed); the scan alone, not a training step, so the effect on step time is not measured; other GPUs untested. Earlier results (E1 to E5, C9, Amendment 15) were run with the old default; outputs differ only by rounding (at most 2e-7 relative here).

**Cost.** 196.9 + 165.4 = 362.3 s = **0.10 GPU-h** (estimate 1,000 s, cap 1,100 s), one GPU per session.

## 26. Amendment 17: E4 in the Zoology query format, 4 and 16 pairs (jobs r and s, 2026-12-19; Amendment 18)

**Status: job r's part read by the user (2026-12-19); the completion (job s) written before the user had read it, local branch, not pushed.** Rule, runs and cap committed and pushed before the run (EXPERIMENTS.md Amendment 17, main a5e1e3b). The format change was decided after E4 failed (section 11) and after a one-seed, transformer-only CPU check; C6's rule stays as written; the original E4 runs (section 11) stay in the record beside these. Task `ZoologyMQARTask` (L=256, every pair queried, 32 keys and 32 values), Mamba and the matched transformer, lr 1e-3, 30,000 steps, the rest as Amendment 6a; kernel at its new default (BD 64, 4 warps). Raw runs `results/e4z_a17_runs/`, job record `results/t4_job_r.json`, analysis `results/e4z_a17_analysis.json` (`scripts/analyze_e4.py results/e4z_a17_runs results/e4z_a17 e4z`, which writes `e4z_a17.json`, renamed as for E4; regenerated exactly by `make_all_tables.py`).

**Runs: 10 of 12.** The budget rule (Amendment 9) stopped the queue before Mamba at 4 pairs, seed 2 (projected 7,260 s against the 7,200 s cap), and so the transformer at 4 pairs, seed 2 also did not run. The runs took longer than estimated: Mamba 740.6 to 792.7 s against 595 s, transformer 644.7 to 715.4 s against 476 s (script timers), also longer than Job K's slowest runs (655 / 583 s). The cause is not measured (the transformer, which does not use the kernel, was slower by a similar fraction). Amendment 17d named this case in advance: 4 pairs is then "not assessable: only 2 paired seeds ran".

**Health: all 10 runs healthy** (Amendment 4a, from the job's own record, since checkpoints were not downloaded): parameters finite, no stop by `train()`, no headroom flag; lowest loss scale per run 512 (Mamba 16 pairs, seeds 0 and 2; transformer 16 pairs, seed 2) to 65,536; largest fp16 tensor at most 0.0011 of the limit. The gate (the first two Mamba runs) passed.

| pairs | Mamba seq acc (seeds 0, 1, 2) | transformer seq acc (seeds 0, 1, 2) | Mamba token acc | transformer token acc | paired seq acc difference (95% interval) | C6 rule (17c) |
|---|---|---|---|---|---|---|
| 4 (job r, seeds 0 and 1) | 0.999, 0.995, not run | 1.000, 1.000, not run | 1.000, 0.999 | 1.000, 1.000 | -0.003 +- 0.025 (n=2) | not assessable: only 2 paired seeds ran (superseded by the next row) |
| **4 (with job s, seed 2; Amendment 18)** | 0.999, 0.995, 0.990 | 1.000, 1.000, 1.000 | 1.000, 0.999, 0.998 | 1.000, 1.000, 1.000 | -0.005 +- 0.011 | **not resolved** |
| 16 | 0.000, 0.000, 0.000 | 0.000, 0.000, 0.000 | 0.278, 0.280, 0.272 | 0.276, 0.290, 0.287 | +0.000 +- 0.000 | **not assessable: both models failed (not a finding)** |

**Completion (Amendment 18, job s, 2026-12-19).** The two skipped runs (4 pairs, seed 2), same code and settings as job r, kernel launch setting recorded (BD 64, 4 warps at n=16, no environment override: the default job r used), in series on one GPU under the budget rule of Amendment 18. Both healthy: Mamba lowest loss scale 2,048, transformer 16,384, parameters finite, no stop, no headroom flag (largest fp16 tensor 0.0007 of the limit). Mamba 0.990, transformer 1.000. **C6 at 4 pairs, rule of 17c with 3 paired seeds: "not resolved"**: every Mamba seed is at or above 0.9, and the paired difference -0.005 +- 0.011 (95% t-interval, df = 2) includes 0. This completion was decided after seeds 0 and 1 were seen (Amendment 18). Raw: `results/e4z_a17_runs/` (now 12 runs), `results/t4_job_s.json`.

**Reading.** At 4 pairs: "not resolved" (above). At 16 pairs: "not assessable: both models failed". At 4 pairs both models learned the Zoology format in every seed (sequence accuracy 0.990 to 1.000); in our earlier format at 4 pairs neither did in 5 of 6 runs (section 11). So this is the first evidence that **our Mamba learns MQAR at 4 pairs in this format** (3 seeds, L=256, one setup), and that the format, not the models, kept E4 off the task at 4 pairs. At 16 pairs neither model learned it in any seed (sequence accuracy 0.000, query token accuracy 0.27 to 0.29, the two models within 0.02). Nothing here says whether Mamba's accuracy falls with the number of pairs faster than the transformer's: at 4 pairs both are near 1, at 16 both fail. No composite verdict is computed (17c).

**What it does not show.** Which of the three format differences (every pair queried, value after each query key, power-law query positions) makes the task learnable is not tested. 16 pairs might be learned with more steps, a wider model or another learning rate; none was tried. Three seeds; one GPU type; not a reproduction of Zoology (vocabulary 65, infinite training stream).

**Cost.** 7,320.1 GPU-s = **2.03 GPU-h**, 120 s (1.7%) over the 7,200 s cap approved by the user: the budget rule only stops new runs, and the runs already started took longer than 1.1 x their estimates (as in Job K, 0.9% over). Wall time 3,696.3 s on two T4s. Job s: 1,212.0 GPU-s = **0.34 GPU-h** (estimate 1,402 s, cap 1,800 s; Mamba 669.5 s, transformer 542.5 s, both under their estimates from job r), wall 1,220.5 s; Kaggle charged 0.34 h.

## 27. Amendment 19: MQAR at 16 pairs, is the failure one of optimisation? (job a19, 2026-12-25; exploratory pilot, not a test of C6)

**Status: written 2026-12-25 after the user read the results.** Rule, runs and cap committed and pushed before the run (EXPERIMENTS.md Amendment 19; where and how changed by Amendment 21a before the run: Kaggle, two lanes, wall-clock cap 8,700 s). The pilot was decided **after** job r's 16-pair failure was seen (section 26). Its runs are never used in a reading of C6, which stays "not assessable" at 16 pairs.

**Runs.** Job r's task and training (Zoology format, L=256, every pair queried), 16 pairs, seed 0, **90,000 steps (3 x job r)**; the transformer at learning rates 3e-4, 1e-3 and 3e-3, then (rule 19b) one Mamba run at the transformer's best learnable rate. Driver `scripts/run_a19.py` (main 3d5a643), one Kaggle session on 2 x T4, Triton 3.6.0 (the driver's record shows `triton: None`: bug B21, an import-path slip in the driver, fixed since; each run's config records `scan: kernel` with no launch override, so the default BD 64, 4 warps). A 2,000-step timing run gave r = 1.0 (44.4 s against job r's 48.7 s at step 2,000), so the estimates of Amendment 19d held. Raw runs `results/e4z_a19_runs/`, job record `results/e4z_a19_runs/a19_record.json`, table `results/e4z_a19_tables.md` and `results/e4z_a19_analysis.json` (`scripts/analyze_a19.py`, written and tested before the run; regenerated exactly by `make_all_tables.py`).

**Health: all 4 runs healthy** (Amendment 4a): parameters finite, no stop by `train()`, lowest loss scale 256 to 2,048.

| model | lr | steps | sequence accuracy | query token accuracy | lowest loss scale |
|---|---|---|---|---|---|
| transformer | 3e-4 | 90,000 | 0.000 | 0.351 | 256 |
| transformer | 1e-3 | 90,000 | 0.000 | 0.278 | 1,024 |
| transformer | 3e-3 | 90,000 | **1.000** | 1.000 | 2,048 |
| Mamba | 3e-3 | 90,000 | **0.985** | 0.999 | 1,024 |

**Reading (fixed in 19b).** The transformer learns 16 pairs at 3e-3, so the rule ran one Mamba run at that rate; it reached 0.985. By the plain reading written in advance: **job r's Mamba failure at 16 pairs was not a capacity limit of this model at these settings (one seed).** At 1e-3, job r's rate, the transformer still fails at 3x the steps (0.000): more steps alone did not help it. Whether 3e-3 also needs the extra steps is not tested (no 30,000-step run at 3e-3).

**What it does not show.** One seed (seed 0, the seed the rate was chosen on), so it is not a measurement of how reliably either model learns 16 pairs. The Mamba run changed the steps (3x) and the rate (1e-3 to 3e-3) together, so it cannot say which mattered for Mamba. Nothing about C6, about other pair counts, or about our original format. A test at fresh seeds would need its own amendment.

**Cost.** Script timers: 2,017.6, 2,022.4 and 1,905.4 s for the three transformer runs, 2,194.2 s for Mamba, 54.7 s for the timing run: 8,194.3 GPU-s = **2.28 GPU-h**, in 6,181.3 s of wall-clock on two T4s (cap 8,700 s). Kaggle charges session wall-clock (section 18): the session took 6,182.0 s, about **1.72 h** of quota. A U-Net session of the same account ran at the same time, so the charge could not be read from the quota alone.

## 28. Amendment 20: which MQAR format difference makes the task learnable (jobs abl0 and abl1, Kaggle CPU, 2026-12-25; exploratory, tiny scale, CPU, transformer only)

**Status: written 2026-12-25 after the user read the results.** Rule, cells and analysis committed and pushed before the runs (EXPERIMENTS.md Amendment 20; Amendment 21b moved the runs to two CPU-only Kaggle sessions, one per seed, one run at a time, 4 threads per run). Decided after a one-seed CPU check in which the transformer learned the Zoology format at 4 pairs and not ours (Amendment 17's "why"). Not a test of any claim; no GPU time.

**Runs.** The three format differences, crossed: (1) every pair queried, against half; (2) the value follows each query key; (3) power-law query positions on Zoology's slot grid, against uniform over every position after the context. 2 x 2 x 2 = 8 cells, seeds 0 and 1: 16 runs. Transformer d=64, 2 layers, 2 heads, L=256, 4 pairs, 16 keys and 16 values, AdamW lr 1e-3, 3,000 steps, fp32 on CPU (torch 2.11.0+cpu; each run sets 4 threads, the job's environment record was taken before that and shows the default 2). Main 3d5a643, clean. Raw runs `results/cpu_mqar_ablation_runs/`, tables `results/cpu_mqar_ablation_tables.md` and `results/cpu_mqar_ablation_analysis.json` (`scripts/analyze_mqar_ablation.py`, written before the runs; regenerated exactly by `make_all_tables.py`). Learned = query token accuracy >= 0.9.

| every pair queried | value after query key | power-law positions | token accuracy seed 0 (seq acc) | seed 1 (seq acc) |
|---|---|---|---|---|
| no | no | no (our format) | 0.356 (0.084) | 0.349 (0.086) |
| no | no | yes | 1.000 (1.000) | 1.000 (1.000) |
| no | yes | no | 0.341 (0.087) | 0.332 (0.066) |
| no | yes | yes | 1.000 (1.000) | 1.000 (1.000) |
| yes | no | no | 0.345 (0.001) | 0.335 (0.002) |
| yes | no | yes | 1.000 (1.000) | 1.000 (1.000) |
| yes | yes | no | 0.553 (0.054) | 0.565 (0.066) |
| yes | yes | yes (Zoology) | 1.000 (1.000) | 1.000 (1.000) |

**Reading (rule 20b).** Both seeds show the gap (ours not learned, Zoology learned), so both count. **Power-law positions: sufficient and necessary in both seeds**: switched on alone from our format, 1.000 in both; switched off alone from the Zoology format, 0.553 and 0.565. Every pair queried and the value after the query key: **neither sufficient nor necessary**. Main effects on token accuracy (descriptive, no interval with 2 seeds): power-law positions +0.603, every pair queried +0.052, value after the key +0.051. Every cell with power-law positions learned; no cell without them did.

**How to read the third switch.** In the cells without the value echo, switching to power-law positions also moves the queries onto Zoology's slot grid (stated in Amendment 20a). In the cells with the echo, the queries are on the grid either way, and only the weights change; there, uniform weights give 0.341 / 0.332 and 0.553 / 0.565, power-law weights 1.000. So at least in those cells the power-law weighting, not the grid, is what the switch changes. Why power-law positions help (for example, queries close to their key are easier and seed the learning) is not tested.

**Reproducibility.** The two cells of seed 0 that were run on the laptop the night before (`results/cpu_mqar_ablation_laptop_runs/`) give the same final token and sequence accuracy as their Kaggle runs. They are a check only and not used in the reading (Amendment 21b).

**What it does not show.** Two seeds, one size, 3,000 steps, one learning rate, the transformer only. "Not learned in 3,000 steps" can be "slower" rather than "never". Nothing about Mamba, about 16 pairs, about E4's 30,000-step runs, or about C6.

**Cost.** CPU only: per run 751.4 to 813.8 s; sessions 6,162.7 s (seed 0) and 6,397.5 s (seed 1). CPU-only Kaggle sessions do not draw on the GPU quota (the quota rose by 0.09 h in 5.3 minutes with these two and one GPU session running: one session at 1x).

## 29. Mamba-2 SSD: a Triton kernel, forward and backward (jobs ssd and ssdb, 2026-12-25)

**Status: written 2026-12-25.** Runs 1 to 3 were read by the user. Run 4 (after the B22 fix) was written up before the user read it and merged under the rule of the user's goal for the evening (merge if every GPU test passes). No speed claim beyond the shapes measured.

**What was built.** `mamba/ssd_triton.py` computes the chunked SSD scan of section 4 (scalar decay per head, $B$ and $C$ shared across heads, Euler input
$\tilde x_t = \Delta_t x_t$) with six Triton kernels and a hand-written backward. It is reached only through a new registry `SSD_SCANS = {"torch": ssd_scan, "kernel": ssd_scan_triton}` in
`mamba/ssd.py`. No model uses SSD, so nothing in v1.1 changes. Ground truth is `ssd_scan` (section 4), which equals the recurrent and quadratic forms of `ssd_ref.py` in fp64.

**Algorithm.** Time is split into chunks of $Q$ steps. With $S_t$ the within-chunk cumulative log decay and $T_c = S_{Q-1}$ the chunk's whole log decay:
1. chunk state $Z_c = B^\top \mathrm{diag}(e^{T_c - S})\,\tilde x$;
2. state passing $H_{c+1} = e^{T_c} H_c + Z_c$ (a sequential loop over chunks, the state held in registers);
3. output $y = (M \circ C B^\top)\,\tilde x + \mathrm{diag}(e^{S})\, C H_c + D x$, with $M_{ts} = e^{S_t - S_s}$ for $s \le t$.

Every exponent is $\le 0$, so nothing overflows. A ragged last chunk is padded with $\Delta = 0$ and $x = 0$: decay 1, input 0, so the state passes through unchanged.

**Backward.** The inter-chunk adjoint is the forward recurrence run backwards. The decays are shifted by one: $\Lambda_c = R_c + e^{T_c}\Lambda_{c+1}$, where $R_c = C^\top \mathrm{diag}(e^S) G$ is the direct part of the adjoint of $H_c$. Then $\partial Z_c = \Lambda_{c+1}$, $\partial T_c = e^{T_c}\langle H_c, \Lambda_{c+1}\rangle$ and $\partial H_0 = \Lambda_0$.

Inside a chunk, the product $P = M \circ (G \tilde x^\top)$ gives $dC = P B$ and $dB = P^\top C$. $dS$ is the row sums minus the column sums of $P \circ C B^\top$. A reverse cumulative sum takes $dS$ back to $\Delta$ and $A$.

$B$ and $C$ are shared across heads, so their gradients are written as per-head partials and summed in torch. There are no atomics, so runs are bit-identical.

**Tiling (bug B20, found on the first T4 run).** The first version held whole-chunk tiles. At $Q = 128$, or at $n = p = Q = 64$, the operands of `tl.dot` needed 66,560 to 115,712 bytes of shared memory, against the T4's 65,536. Ten tests and the benchmark failed with Triton's OutOfResources error.

Every chunk kernel now works on tiles of at most 32 time steps by 32 columns of $p$:
- contractions over time loop over 32-step blocks;
- the output kernel runs one program per (row block, $p$ block) and loops over the column blocks $k \le i$;
- the backward chunk kernel is split in two: a row kernel ($dC$ and the row sums in $dS$) and a column kernel ($d\tilde x$, $dB$, the column sums in $dS$, and the chunk-state term $q$).

Everything summed over $p$ is linear in $p$, so it is written as per-block partials and summed in torch, which is exact. Before the second GPU run, a CPU mirror of every tiled program (`ssd_spec.tiled_forward` / `tiled_backward`) was checked in fp64 against autograd, at the kernel's tile sizes and at small tiles where many blocks meet in a chunk: 14 tests pass, and 20 of 20 bugs planted in the mirror are caught (`scripts/planted_bugs/plant_ssd_tiles.py`).

**Checked before the GPU.** `mamba/ssd_spec.py` writes every kernel step as plain tensor code with no autograd. In fp64 it equals autograd through `ssd_scan` to 1e-10: all 7 gradients, 16 tests. Bugs planted in a scratch copy of the spec: 25 of 25 caught.

**Tests on the T4.** `tests/test_ssd_kernel.py`, 39 tests (38 need a GPU). The tolerances were committed before the first GPU run and have not changed (B19 changed only how an exactly zero reference is compared, from 0/0 = nan to an exact-zero requirement):
- fp32 against `ssd_scan` in fp64: $y$ and the final state within 1e-5 at ordinary decay, 1e-4 at fast decay ($\Delta \times 20$, $L = 1000$); every gradient within 1e-4.
- seven shapes, including $L$ not a multiple of $Q$, $L < Q$, $L = 1$, and padded $p$ and $n$;
- chunk sizes 16 to 128 agree;
- fp64 kernel equals fp64 `ssd_scan` to 1e-10, plus `gradcheck` at a tiny shape;
- bit-identical reruns; gradients only where needed; non-contiguous inputs.

Results on one Kaggle T4 (torch 2.11.0+cu130, CUDA 13.0, Triton 3.6.0; `results/ssd_kernel_t4/`, tables by `scripts/analyze_ssd_kernel.py`):

| run | code | passed | failed | skipped | what failed |
|---|---|---|---|---|---|
| 1 | untiled (bcb0de4) | 27 | 11 | 1 | 10 shared-memory errors (B20); 1 test-helper 0/0 (B19) |
| 2 | tiled (5478d3d) | 37 | 1 | 1 | dA at $L = 1$ without $h_0$: reference exactly 0, kernel 1.25e-10 |
| 4 | B22 fix (6b1d0bb) | **38** | **0** | 1 | none |

The skipped test checks the CPU error path. **Run 2: 37 of 38 under the pre-set rule.** The one failure is the rule added after run 1 (B19): where the fp64 reference is exactly zero, the kernel must be exactly zero. The failing case is $(b, l, h, p, n, Q) = (1, 1, 1, 1, 1, 16)$ without $h_0$ and with a final-state gradient: $dA$, one element, kernel 1.2479e-10.

**The zero is structural (bug B22).** At $l = 1$ without $h_0$, $A$ does not affect the output or the final state: the only decay factor is $e^{S_0 - S_0} = 1$. Checked in fp64 on the CPU: the outputs for $A$, $0.5A$ and $3A$ are bit-identical, and the reference $dA$ is exactly 0 in 200 of 200 random draws without $h_0$ and in 0 of 200 with $h_0$. So the fp32 kernel should give exactly 0 too. The CPU mirror reproduces the kernel's value exactly. The diagonal term $v = e^{S_t - S_t} (C_t \cdot B_t)\, g_t \tilde x_t$ does not depend on $S$, but it entered $dS$ twice: as $+v$ in the row kernel and as $-v$ in the column kernel. The column kernel also subtracts the chunk-state term $q$, so $-v - q$ was rounded before $+v$ was added back. That left $1.86 \times 10^{-9}$ in $dU_0$, and $dA = \Delta_0 \times 1.86 \times 10^{-9} = 1.2479 \times 10^{-10}$. A note written after run 2 called this "fp32 rounding, not a kernel error". That was wrong: the error was in how the kernel split a term that has no gradient.

**Fix.** The diagonal $t = s$ is masked out of both $dS$ sums before they accumulate. It stays in $dC$, $dB$ and $d\tilde x$, which depend on it. This changes nothing in exact arithmetic. No tolerance and no existing test was changed. A new CPU test requires the fp32 mirror's $dA$ to be exactly 0 in this case (4 shapes, 20 draws each); it fails on the old mirror. **Run 4, with the fix: 38 of 38 GPU tests pass.**

**Planted bugs in the kernel.** One at a time in a scratch copy on the T4 (`scripts/ssd_kernel_mutants.py`), stopping at the first failing test (pytest `-x`). Run 2: 46 caught, none survived. But 6 of them stopped at the failure the unchanged code also has, so only 40 of 46 were caught by tests the unchanged code passes. **Run 4: 49 of 49 caught, by tests the unchanged code passes.** That is the 46 updated for the fix, plus 3 new bugs on the diagonal mask. On the CPU, the mirror's planted bugs: 23 of 23 caught (20 before, plus the same 3 mask bugs).

**Benchmark (run 2; runs 3 and 4 below).** fp32; $b = 2$, $h = 8$, $p = 64$ (so $d = 512$), chunk 64. Each cell is the median of 20 calls after 3 warm-ups, in ms. Columns: `ssd_scan` (PyTorch), the SSD kernel, and the Mamba-1 kernel at equal state size. SSD and Mamba-1 are different layers, so this compares cost at equal state, not equivalent computations.

| pass | $n$ | $L$ | PyTorch SSD | SSD kernel | Mamba-1 kernel | PyTorch / kernel |
|---|---|---|---|---|---|---|
| fwd | 16 | 256 | 1.942 | 0.370 | 0.425 | 5.24 |
| fwd | 16 | 1024 | 2.055 | 0.489 | 1.503 | 4.20 |
| fwd | 16 | 4096 | 3.404 | 0.949 | 2.834 | 3.59 |
| fwd | 64 | 256 | 1.930 | 0.713 | 1.183 | 2.71 |
| fwd | 64 | 1024 | 2.150 | 1.894 | 4.346 | 1.14 |
| fwd | 64 | 4096 | 3.908 | 6.879 | 8.895 | 0.57 |
| fwd+bwd | 16 | 256 | 4.466 | 1.583 | 2.538 | 2.82 |
| fwd+bwd | 16 | 1024 | 4.794 | 3.087 | 8.831 | 1.55 |
| fwd+bwd | 16 | 4096 | 7.995 | 5.297 | 16.888 | 1.51 |
| fwd+bwd | 64 | 256 | 4.600 | 2.141 | 4.806 | 2.15 |
| fwd+bwd | 64 | 1024 | 5.276 | 6.379 | 13.294 | 0.83 |
| fwd+bwd | 64 | 4096 | 11.664 | 15.901 | 34.588 | 0.73 |

Read plainly (ranges over runs 2, 3 and 4):
- At $n = 16$ the kernel is faster than the PyTorch chunked form: 3.2 to 5.2 times forward, 1.5 to 3.0 times forward and backward.
- At $n = 64$ it is faster only at short lengths. Forward: 2.68 to 2.82 times at $L = 256$, 1.12 to 1.14 at 1024, and slower at 4096 (0.56 to 0.57). Forward and backward: 2.13 to 2.23 times at 256, and slower from 1024 (0.78 to 0.83 at 1024, 0.73 to 0.80 at 4096). This is one tiling (32 x 32 blocks, 4 warps), never tuned.
- It uses less peak memory than the PyTorch form at every shape (in the table files).
- It is faster than the Mamba-1 kernel at equal state size in every row of runs 2 and 3, and in every row of run 4 but one: forward at $n = 16$, $L = 256$, where the two take the same time (0.421 ms, within 0.1%). That compares different layers, and the Mamba-1 kernel runs the launch setting tuned in Amendment 16.

Run 3 is a repeat with the same kernel code (job ssdb). Run 4 is the full job again after the B22 fix, which changes two sums in the backward. Both are compared with run 2 in `results/ssd_kernel_t4/bench_run2_vs_run3.md` and `bench_run2_vs_run4.md`. Against run 2, 34 of 36 cells of run 3 are within 9%. The largest change of any cell is 30% in run 3 and 29% in run 4, both in the Mamba-1 kernel's forward at $n = 64$, $L = 1024$. One machine; the spread within each run (min, max) is in the table files. The tables are regenerated exactly by `make_all_tables.py`.

**Cost.** Script timers: run 1 197.7 s, run 2 235.9 s, run 3 42.2 s, run 4 246.1 s (tests on GPU 0 and planted bugs on GPU 1 run at the same time, so these are wall-clock). Kaggle charge: runs 1 and 2 about 0.14 h together, from quota readings; run 3 about 0.03 h, an estimate from the session length; run 4 at most 0.09 h, from push to the first reading of COMPLETE. Other sessions of the user's ran at the same time, so runs 3 and 4 could not be read from the quota alone.

**What it does not show.** One GPU model, one Triton version, three benchmark runs on one machine, no tuning of the tiles. fp32 and fp64 only, no fp16 path. $p, n \le 128$. No model is trained with SSD, and nothing about Mamba-2's accuracy follows. Speed is measured at the shapes above only.

## 32. Amendment 24: SSD kernel tile sweep on the T4 (job ssdt, 2026-12-25; null result)

**Status: written 2026-12-27 after the user read the results.** Rule, settings and scripts committed and pushed before the run (EXPERIMENTS.md Amendment 24, merged as PR #6, 6232545; the job ran from b43b4ea, the merged commit). Rule fixed in advance: tiles are chosen on the benchmark shapes only; the default changes only if a setting is faster in **every** benchmark cell, and then the full SSD GPU tests must pass with it (38 of 38, tolerances unchanged).

**Runs.** 27 settings (query tile 16, 32 or 64; state tile 16, 32 or 64; 2, 4 or 8 warps), each timed by `scripts/bench_ssd.py` in 12 cells (forward, and forward plus backward; d_state 16 and 64; L = 256, 1,024 and 4,096), on one T4. The default (32, 32, 4 warps) was timed first and last; the reference per cell is the faster of its two timings. Script `scripts/sweep_ssd_tiles.py`, summary `scripts/analyze_ssd_tiles.py` (`results/ssd_tiles_tables.md`).

**Result: no setting is faster than the default in every cell, so the default stays** and no test rerun was needed. 24 of the 27 settings were timed; the three with 64 x 64 tiles did not compile on the T4, needing 65,792 to 81,920 bytes of shared memory against the T4's 65,536. The best by geometric mean, (32, 64, 4 warps), has a time ratio of 0.800 and is faster in 7 of 12 cells (forward at d_state 64 down to 0.282), but slower in others (worst 1.308, forward plus backward at d_state 64, L = 256). The default's own two timings differ by up to 56% in one cell, so single-cell differences of that size are within the run-to-run spread of this benchmark.

**What it does not show.** One T4, one Triton version (3.6.0); per-cell timings of one session; nothing about a model using the SSD kernel (none does). A per-shape choice of tiles might be faster, but the amendment chose one default for all shapes.

**Cost.** Session 791.4 s (script 791.2 s), one GPU, about 0.22 GPU-h.

## 30. Amendment 22: C6 at 16 pairs in the Zoology format, lr 3e-3, 90,000 steps, fresh seeds 1 to 3 (job a22, 2026-12-25)

**Status: written 2026-12-25 after the user read the results.** Rule, runs, cap and analysis committed and pushed before the run (EXPERIMENTS.md Amendment 22, main 23000cb; the job ran from that commit). The learning rate 3e-3 was picked by the A19 pilot on the transformer (seed 0) and is used for both models; it was not tuned for Mamba. Seed 0 is not used.

**Runs.** Job r's task and training (Amendment 17a: Zoology format, L=256, every pair queried), 16 pairs, lr 3e-3, 90,000 steps, seeds 1, 2, 3, both models; Mamba on GPU 0 and the transformer of the same seed on GPU 1, started together. Driver `scripts/run_a22.py`, tables `scripts/analyze_a22.py`, both tested before the run.

**Health: all 6 runs healthy** (Amendment 4a, from the job's record): parameters finite, no stop by `train()`, lowest loss scale 128 to 32,768.

| seed | Mamba sequence accuracy (token) | transformer sequence accuracy (token) |
|---|---|---|
| 1 | **0.997** (1.000) | 0.000 (0.277) |
| 2 | 0.000 (0.274) | **1.000** (1.000) |
| 3 | **0.974** (0.998) | 0.000 (0.279) |

**Reading by the rule fixed in advance (17c, applied mechanically): "against"**, because a Mamba seed is below 0.9 (rule 3). The paired difference, Mamba minus transformer, is +0.324 +- 2.848 (95% t, df = 2): **not resolved**, the interval includes 0 (token accuracy +0.239 +- 2.075, not resolved). As Amendments 17c and 22c state, the label is C1's rule applied per pair count; it does not map onto C6's sentence (accuracy falling with pairs faster for Mamba), and **no overall C6 verdict is computed**. The 64-pair arm did not run, so there is no trend across pair counts to describe.

**What the runs show, in words.** Every run is bimodal: it either learned (sequence accuracy above 0.97) or stayed on the plateau (token accuracy 0.274 to 0.279, sequence accuracy 0.000). Mamba learned in 2 of 3 seeds, late: first periodic eval at 0.5 or above at steps 42,500 and 62,500 (0.9 or above at 47,500 and 70,000). The transformer learned in 1 of 3, early (10,000). With three seeds, which seed a run has decides more than which model it is; the paired interval is wide for that reason. The pattern of exactly one model learning per seed is not a sign of interference: the two runs of a seed are separate processes on separate GPUs with separate folders, and in A19 at the same settings both learned at seed 0 (section 27); at the observed success rates, exactly one learning in each of three seeds has a probability of about 1 in 8. Whether run-to-run nondeterminism, and not only the seed, contributes is not measured here. *Dated note, 2026-12-27:* it was measured afterwards (probe pa23, section 31): two copies of the same configuration differed in training loss by up to 0.075 (Mamba) and 0.143 (transformer) within 1,000 steps, so the "seed effect" above includes run-to-run non-determinism, not only the seed.

**What it does not show.** How reliably either model learns 16 pairs (3 seeds; success rates are not estimated); anything at 64 pairs; whether more steps would let the stuck runs learn (Mamba learned late, after 40,000 steps); other learning rates for Mamba.

**Cost.** Script timers: Mamba 2,209.0, 2,187.9, 2,182.8 s; transformer 1,963.8, 1,934.5, 1,915.6 s: 12,393.6 GPU-s = 3.44 GPU-h, in 6,588.0 s of driver wall-clock on two T4s (cap 9,000 s). Kaggle charges session wall-clock: 6,588.6 s, about 1.83 h. The 64-pair arm was stopped by the budget rule before its probe (projected 9,969.3 s against the cap).

## 31. Amendment 23: how often each model learns MQAR at 16 pairs, 11 fresh seeds per model (jobs a23s1 and a23s2, 2026-12-25 and 26)

**Status: written 2026-12-27 after the user read the results.** The endpoint, the test, the early-stop rule and the number of runs were fixed in EXPERIMENTS.md Amendment 23 **before any run**: commit 6c6c3cb ("Amendment 23: learning success at 16 pairs, 11 seeds per model, Fisher exact; ...; before any run"), merged to main as PR #8 (5f636fb, 2026-12-25 16:31 UTC); the first session was pushed at 16:32 UTC. **n = 11 per model (seeds 4 to 14) was fixed in that commit**, as the largest n that fits the 7.0 GPU-h cap with a 15% margin if no run stops early; the amendment also states the planning power, 0.218 at success rates 0.67 against 0.33. Seeds 0 to 3 (A19, A22) were not used.

**Runs.** Amendment 22's task and training (Zoology format, L = 256, every pair queried, 16 pairs, 90,000 steps at most), lr 3e-3 for both models, 22 runs, packed 3 per T4 (Mamba on one GPU, the transformer on the other; packing measured by probe pa23, below). Learned = the 256-sequence check evaluation at sequence accuracy 0.99 or above at two consecutive checks (every 2,500 steps; the run then stops), or the scored evaluation on the full 1,024-sequence set at 0.9 or above. Test: two-sided Fisher exact on the learned counts, alpha 0.05; Clopper-Pearson 95% intervals. Two sessions: 10 runs were cut at the end of the first and resumed from their checkpoints in the second (logs continuous, no step repeated). Worker `scripts/a23_run.py`, driver `scripts/run_a23.py`, analysis `scripts/analyze_a23.py`, all tested before the runs (planted bugs: section 13).

**Health: all 22 runs healthy** (Amendment 4a; lowest loss scale 64 to 2,048), all 22 finished; none failed or was replaced.

| model | learned | success rate (Clopper-Pearson 95%) | median first check at 0.9 or above (learned runs) |
|---|---|---|---|
| Mamba | 7 of 11 (seeds 5, 6, 7, 8, 9, 12, 14) | 0.636 (0.308 to 0.891) | 40,000 |
| transformer | 1 of 11 (seed 7) | 0.091 (0.002 to 0.413) | 20,000 (one run) |

Per-run table: `results/e4z_a23_tables.md`. Every run is bimodal, as in A22: learned (scored sequence accuracy 0.991 to 1.000) or stuck (sequence accuracy 0.000, token accuracy 0.272 to 0.284).

**Reading by the rule fixed in advance: resolved at 16 pairs under these settings** (Fisher two-sided p = 0.0237; Mamba 7 of 11, transformer 1 of 11; intervals as in the table). **This is not a C6 verdict**: C6 is about accuracy falling with the number of pairs, which one pair count cannot show, and C6's row in section 15 is unchanged.

**What the result is about.** The learning rate 3e-3 was chosen on **one transformer pilot run** (A19, seed 0, section 27) and used for both models without tuning either. The transformer learned in 1 of 11 runs here (and 1 of 3 in A22), which suggests that 3e-3 is not a good rate for the transformer at these settings. So the result says that, at this one learning rate, size (d = 64, 2 layers) and step budget, Mamba learned 16-pair MQAR more often than the transformer. It does not say which architecture can solve MQAR, or which would learn it more often with each model at a tuned rate. A transformer learning-rate sweep is listed as future work (README).

**Run-to-run non-determinism (measured before the runs, probe pa23).** The same configuration (A22's seed 1, 1,000 steps), run twice per model at the same time on the two T4s of one session, did not give identical runs: the largest difference between the two copies' training losses (logged every 100 steps) was **0.075 for Mamba and 0.143 for the transformer**; the transformer's copies differed already at step 100 (3.423 against 3.447). The source is not identified, and this check cannot separate run-to-run non-determinism from a difference between the two GPUs. So the variation between runs in this section, and in sections 27 and 30, includes non-determinism, not only the seed: a seed does not fix whether a run learns.

**Packing (probe pa23, 242.1 s session).** 1 to 4 concurrent runs per T4: 3.481, 4.157, 4.268 and 4.327 full runs per hour over both GPUs, the slowest copy 1.00, 1.76, 2.70 and 3.43 times slower than alone; GPU memory under 12% at every k; the 4 CPUs were the limit. The rule fixed before the probe (most runs per hour, no copy more than 3 times slower, memory under 90%) picked k = 3: 23% more runs per hour than unpacked. A 200-step timing at 64 pairs (32.6 and 33.8 steps per second alone) puts a 90,000-step 64-pair run at about 2,900 s (Mamba) and 2,800 s (transformer) on one T4 (an estimate; no 64-pair result is reported).

**What it does not show.** One learning rate, chosen on the transformer; one size; one step budget; one GPU type; nothing at 4 or 64 pairs; nothing about what the stuck runs lack. Mamba learned late (first check at 0.9 or above from 17,500 to 57,500 steps), so a shorter budget could give a different count.

**Cost.** Driver wall-clock 10,561.4 s (session 1) and 6,428.7 s (session 2): 16,990.1 s = 4.72 h of Kaggle session time; with the 180 s start-up allowance per session, 17,350.1 s = 4.82 h of the amendment's 7.0 h cap. Runs were packed three to a GPU, so their script timers (94,264.0 s in sum) overlap and are not GPU-seconds.

## 33. Amendment 25: MQAR format ablation, six more seeds (jobs abl2 to abl7, Kaggle CPU, 2026-12-25; exploratory, tiny scale, CPU, transformer only)

**Status: written 2026-12-27 after the user read the results.** Committed and pushed before the runs (EXPERIMENTS.md Amendment 25, f137fda, merged as PR #7). The runs are Amendment 20's (section 28) with seeds 2 to 7, 48 runs, read by the same rule; the analysis script is unchanged except that it now takes several run folders (seeds 0 and 1 are in one, 2 to 7 in another).

**Result.** Over seeds 0 to 7, **the format gap reproduces in 6 of 8 seeds (0, 1, 2, 3, 5, 6)**, and in all six, power-law query positions alone are sufficient and necessary (main effect on token accuracy +0.525 over all 8 seeds; every pair queried +0.018, value after the query key +0.025). Over the new seeds 2 to 7 alone: the gap in 4 of 6, the same reading for power-law positions (main effect +0.499). **Two seeds are exceptions.** Seed 4: our own format was learned (token accuracy 0.971, sequence 0.943), and two cells with power-law positions were not (every pair queried with power law, 0.344; value after the key with power law, 0.323). Seed 7: the Zoology corner was not learned (0.596). Tables: `results/cpu_mqar_ablation_a25_tables.md` and `results/cpu_mqar_ablation_a25_s2to7_tables.md`.

**What it does not show.** As section 28: one size, 3,000 steps, one learning rate, the transformer only, CPU. The exceptions say that at 3,000 steps whether this tiny model learns a format is itself not reliable; nothing here is about Mamba, about 16 pairs or about C6.

**Cost.** CPU only: 687.8 to 906.5 s per run; six sessions of 5,601.4 to 6,735.7 s; not charged to the GPU quota.

# Part IV. Results by claim

## 15. Results by claim

**Final at v1.2 (2026-12-27): the project is closed and no reading below will change.** Criteria as fixed in EXPERIMENTS.md ("What would count for and against each claim"); readings as the amendments define them. Every run below passed the health rule of Amendment 4a unless stated. 3 seeds per cell; 95% t-intervals with df = 2 (factor 4.30).

| Claim | Reading | Evidence (one line) | Section |
|---|---|---|---|
| C1 Mamba extrapolates in length (E1) | **against**, as written | at L=4096 with the lr the rule picks (1e-3): 0.473 / 0.935 / 0.793 (needs all three at 0.9 or above); paired difference to the transformer +0.671 +- 0.607 (resolved, Mamba higher). The transformer is at chance there. Why Mamba falls short of the paper's extrapolation is not known | 9. Exploratory, after the reading: at 150,000 steps still 0.612 / 1.000 / 0.419 (section 24) |
| C2 Selection is necessary for Selective Copying (E2a, E3) | **for**, one task | default Mamba 1.000 in 3 of 3 seeds, all-fixed 0.000 in 3 of 3 (token accuracy 0.636 / 0.600 / 0.620); rule of Amendment 7b written before the all-fixed data. Scope: Selective Copying L=512, lr 1e-3, 40,000 steps, one machine type | 9, 10 |
| C3 Which of delta, B, C matter (E3) | **not resolved** (task at the ceiling) | on induction heads (L=256, 25,000 steps) every single ablation and the all-fixed model reached 1.000 in all seeds: all paired differences 0.000 with zero-width intervals. This does not mean they do not matter: all-fixed gets 0.000 on Selective Copying (C2) | 12, 10 |
| C4 The convolution matters little or a lot | **not resolved** | without it 0.930 / 0.487 / 0.916 against 1.000; paired difference -0.222 +- 0.625. The direction (lower in all three seeds) is an observation only | 12 |
| C5 Exact ZOH changes nothing measurable | literal reading "no difference"; **uninformative** | interval includes 0 and has zero width because both forms are at 1.000; a task that cannot separate the all-fixed model from the default cannot show two discretisations differ | 12 |
| C6 Mamba's MQAR accuracy falls faster with pairs (E4) | **no reading** | 24 runs healthy; neither model learned the task in 23 of 24 runs (sequence accuracy 0.000 to 0.057; one transformer run at 4 pairs reached 1.000); all four paired differences not resolved. A diagnostic pilot (Amendment 13: 3 learning rates, 4 and 8 pairs, seed 3, 6,000 steps) found no setup in which the transformer learns (best 0.052 at 4 pairs). In the Zoology query format (Amendments 17, 18; 12 runs, all healthy) both models learn 4 pairs and neither learns 16: 4 pairs **not resolved** (Mamba 0.999 / 0.995 / 0.990, transformer 1.000 x 3, difference -0.005 +- 0.011), 16 pairs not assessable (both 0.000). Our original format was not learnable by either model | 11, 22, 26 |
| C7 Parity at small scale (E5) | **resolved difference, Mamba lower; parity not claimed** | 3 healthy paired seeds, each model at its own pilot-picked lr (Mamba 1e-2, transformer 3e-3): validation loss difference Mamba minus transformer -0.0623 +- 0.0177 nats, interval -0.080 to -0.045, not within +-0.05. The models were tuned unequally well (one-seed 610-step pilots). Conditions: one dataset, one size, pilot-picked rates. A finer symmetric grid (Amendment 12) changed neither pick, so this is the only reading | 19, 21 |
| C8 Per-token cost (E6) | measured once at d=256, 4 layers; not repeated at larger widths | | 5 |
| C9 Selective delta helps length generalisation on induction heads (Amendment 14) | **for**, one task | pre-registered, fresh seeds 3 to 7, all runs healthy: at L=4096 default minus no-delta +0.474 +- 0.414 (+0.060 to +0.889; default higher in 5 of 5 seeds). Secondary lengths 1024 and 16384 not resolved. Scope: induction heads trained at L=256, lr 1e-3, d=64 | 20, 23 |

**Dated note, 2026-12-25 (no reading changes).** Two exploratory follow-ups to C6, neither a test of it: in the Zoology format at 16 pairs, the transformer learned the task at lr 3e-3 and 90,000 steps and one Mamba run at those settings reached 0.985 (seed 0 only; section 27); on CPU at 4 pairs, power-law query positions alone decided whether the transformer learned the format (section 28). C6 stays "no reading" at 16 pairs until a test at fresh seeds is run under its own amendment.

**Dated note, 2026-12-25, after Amendment 22 (section 30).** At 16 pairs, fresh seeds 1 to 3, lr 3e-3, 90,000 steps: rule 17c's label is **"against"** (one Mamba seed below 0.9); the paired difference +0.324 +- 2.848 is **not resolved**. Every run was bimodal (learned above 0.97, or stuck near 0.277 token accuracy); Mamba learned in 2 of 3 seeds (from steps 42,500 and 62,500), the transformer in 1 of 3 (from 10,000). The seed effect dominates. **No overall C6 verdict**; the C6 row above is unchanged.

**Dated note, 2026-12-27, after Amendment 23 (section 31).** At 16 pairs, lr 3e-3, up to 90,000 steps, 11 fresh seeds per model (n fixed in the amendment before the runs): **resolved at 16 pairs under these settings** (Fisher two-sided p = 0.0237; Mamba learned 7 of 11, 0.636, Clopper-Pearson 0.308 to 0.891; transformer 1 of 11, 0.091, 0.002 to 0.413). **Not a C6 verdict.** The learning rate was chosen on one transformer pilot run (A19, seed 0), and the transformer's 1 of 11 suggests it is not a good rate for the transformer: the result is about these settings, not about which architecture can solve MQAR. Run-to-run variation includes measured non-determinism (section 31), so A22's "seed effect" (note above) is not the seed alone. The C6 row above is unchanged.

Not run: E2b (Selective Copying at L=4096, deferred by Amendment 3), E6 at larger widths, E3 variants other than the ones above on Selective Copying.

# Part V. Numerical failures: bugs B14 and B15

## 16. Numerical failures: bugs B14 and B15

**What happened.** Job I (E1 and E2a, 18 runs) ended with 6 of 9 Mamba runs numerically failed in fp16 and none of the 9 transformer runs: three Mamba runs finished with all-NaN weights and optimiser state, two had their fp16 loss scale collapse to 9e-10 and 2e-16 (updates underflow), and one learned but ended at scale 1e-7. The literal criterion outputs (C1 "against", C2 "not resolved") were therefore not tests of the claims, and they were reported that way (section 7).
**B14.** An instrumented re-run found the first non-finite tensor: the fp16 product `y * silu(z)` in the Mamba mixer overflowed 65,504 although `y` itself did not (section 8.2). The fix keeps that product and `out_proj` in fp32 (`MambaMixer._gated_out`); the cost is Mamba steps 12% to 18% slower (section 8.4). In the repeat, the fp32 product reached 1.55 times the fp16 limit in one run and 0.68 in another, which means the fix mattered (section 8.7).
**B15.** Why were the weights NaN when `GradScaler` skips non-finite steps? At a loss scale of about 1e-40 or less, `1/scale` is infinite in fp32, `unscale_` multiplies finite gradients by infinity or NaN after it has tested them, `found_inf` stays 0, and the step writes NaN into the weights (section 8.6). Reproduced on the CPU and on a T4 with a 30-line script (`scripts/gradscaler_nan_repro.py`; a matching report exists in the PyTorch issue tracker, nothing was filed or commented). `train()` now stops with finite weights when the loss scale falls below 1; the health rule (Amendment 4a) calls a run failed if its parameters are non-finite, its loss scale is below 1 at any logged point, or `train()` stopped it. A read-only fp16 headroom record is logged every 500 steps.
**After the fixes.** Job J repeated the 9 Mamba runs: 0 of 9 failed (section 9). Every later run (E3 grid and all-fixed arm, E4, E5 pilot) was also healthy under the same rule.
**Not established.** Whether other overflow paths exist at other sizes or learning rates (Mamba at 3e-2 in the E5 pilot reached a fp32 gated product of 2.3e5 times the fp16 limit; that lr was not used); other GPUs and torch versions; why the first Mamba run of a Kaggle session is slow (section 17).

## 8. Bug B14: fp16 overflow of the gated product in the Mamba mixer (diagnosis, fix, speed cost)

All numbers below are in `results/b14/` (reports, job outputs, a gzipped step-by-step history) and were produced by `scripts/diagnose_fp16.py`, `scripts/validate_b14.py` and `scripts/bench_b14_fix.py` on one Tesla T4 (torch 2.11.0+cu130, Triton 3.6.0) or on the laptop CPU where stated. GPU time: 941.2 s (job B14) + 592.5 s (job B14b) = 1,533.7 s = 0.43 GPU-h by the scripts' own timers (budget 0.5).

### 8.1 What was run

Job B14 re-ran the E1 configuration that went NaN fastest in Job I (Mamba, lr 1e-3, seed 1, batch 64, kernel scan, fp16 AMP, the same code as Job I) with read-only probes from step 4,000: for every module output, for the scan's inputs and outputs, and for the gradient that reaches each of them, the count of non-finite values and the largest finite |value|; every parameter gradient; per step the loss, loss scale and whether the optimizer step was skipped; a checkpoint every 250 steps. It stops after 8 consecutive skipped steps.
Same loop, same numerics as `mamba/train.py` (the probes only read). The `scan="fast"` run of the same job reached only 2,310 steps in its 800 s cap (the PyTorch scan on the GPU is about 25 times slower than the kernel here), so its probes (from step 4,000) never started: **that run says nothing**. The kernel-against-model question is answered by the CPU replay below instead.

### 8.2 Result: the first non-finite tensor

- **Reproduced:** the first skipped optimizer step was step 5,165 (loss scale 8,192), and the forward pass was non-finite at that step. 24 of the next 25 steps were skipped too (the scale halves on each), and the run stopped at step 5,189. In Job I the same configuration first collapsed at about step 5,455; a third attempt (job B14b, old mixer, from scratch) had no overflow in 6,612 steps. The kernel's atomic additions are not deterministic, so the step differs between attempts; the failure is a rare large-value event that grows more likely as training proceeds.
- **First non-finite tensor in forward call order, step 5,165:** `layers.1.mixer.out_proj` (the output projection of the second Mamba block), float16, 64 non-finite values = one token times 64 channels. The largest finite value in that tensor was 12,528. Everything before it in call order was finite, including the scan output `y` of the same layer (float16, largest value about 3.1e4, 48% of fp16's maximum 65,504), `delta`, the state, and the logits' inputs. In all, 6 forward tensors are non-finite at that step: the `out_proj` output, the mixer output, the block output, the final norm, the logits (16 values = that one token times the 16 vocabulary entries) and the loss (NaN).
- **Backward:** 53 of the 54 recorded gradients were non-finite (all 22 parameter gradients among them), in backward order starting at the logits' gradient, as expected from a NaN loss. The scan's output gradient arrived non-finite (128 values) before any of its input gradients was computed, so nothing here points to a kernel backward fault.
- **Which value, exactly:** the weights and batch of that step were saved. Forward in fp32 (no autocast, same kernel) is finite everywhere and gives, for layer 1, `max |y| = 31,456` and, for the product that feeds `out_proj`, **`y * silu(z)` = 66,817.8 in exactly one element (batch row 34, last position 255, channel 64), above fp16's 65,504**. That product is not the output of any module (so it was not in the module table); in the old code it is computed in fp16 right before `out_proj`, becomes inf, and `out_proj` turns the whole token's 64 outputs non-finite. Repeating the fp16-autocast forward on the laptop **CPU with the PyTorch scan** (not the Triton kernel) on the same weights and batch gives exactly one non-finite entry in the `out_proj` input and NaN logits, so the overflow is a property of the model's arithmetic and not of the kernel.
- **On the T4 with the kernel** (`results/b14/validate_event.json`), the same weights and batch four ways: old code fp32 finite (loss 1.1e-8); **old code fp16: 16 non-finite logits, loss NaN, all 22 parameter gradients non-finite**; fixed code fp32 finite; fixed code fp16: finite, loss 1.1176e-8 (equal to fp32), all gradients finite, logits relative error against fp32 7.0e-4, argmax agreement 99.58% of positions.

Magnitude history (largest |value| over the batch at the sampled steps, fp16 values as recorded, old mixer):

| step | layer-1 scan output y | layer-1 out_proj output | layer-1 state | delta (layer 1) | logits |
|---|---|---|---|---|---|
| 4,100 | 8,464 | 2,900 | 186 | 15 | 40 |
| 4,500 | 10,912 | 3,944 | 223 | 17 | 44 |
| 4,700 | 11,840 | 4,492 | 262 | 17 | 47 |
| 4,800 | 21,600 | 12,736 | 369 | 21 | 47 |
| 5,100 | 24,064 | 15,264 | 410 | 20 | 52 |

Layer 0's scan output stayed at about 5 throughout; the growth is in layer 1. In the old-mixer continuation that did not overflow (B14b `legacy_scratch`), the largest `out_proj` input (the gated product) at the sampled steps rose from 7,896 (step 4,600) to 28,640 (step 6,200), with a layer-1 `y` of up to 37,900. With the fixed mixer (`fixed_scratch`, one run) the same quantities were 1,400 to 3,800 and `y` 1,800 to 3,800: the trajectories of the two runs differ by about ten times in these magnitudes; with one run each this is an observation and not an explanation.

### 8.3 The hypotheses, as stated before the run

| hypothesis | outcome |
|---|---|
| (a) the scan output `y`, returned in fp16, overflows as states and C grow | **not the first overflow.** `y` reached 47% of fp16's range and was finite; it is the largest input to the tensor that did overflow. The fix also keeps `y` in fp32, because it is only a factor of two from the limit in this run and grows; that part is not tested by an observed overflow (a unit test forces it) |
| (b) in_proj, conv or gate activations overflow | **the gate product `y * silu(z)` overflowed** (silu(z) itself was at most about 6.7). in_proj and conv outputs were far from the limit |
| (c) logits overflow in the tied head | no. Logits were about 53 at the failing step; they became non-finite only because the NaN token propagated. In other trained models logits reach 600 to 2,700 (section 8.5), still far from 65,504 |
| (d) the kernel backward produces non-finite values from finite inputs | not supported: backward non-finite values appear only after the forward NaN, and the saved step overflows identically with the PyTorch scan on CPU. The kernel backward under tiny loss scales was not otherwise probed |

### 8.4 The fix, its tests, its cost

`mamba/block.py`, `MambaMixer`: the scan is called with its input promoted to fp32, so `y` comes back in fp32, and `out_proj(y * silu(z))` runs in fp32 with autocast switched off (`_gated_out`, used by both `forward` and `step`). Parameters, `ssm_ref.py`, the scan backends and the transformer baseline are unchanged; the mixer output is now fp32 under autocast (it was fp16, and was only ever added to an fp32 residual stream).
Tests (`tests/test_block.py`, CPU; `tests/test_ssm_kernel.py`, T4): a mixer with `D = 2e4` and a scaled gate weight whose fp32 `y * silu(z)` is above 65,504 while `y` is below it; one with `D = 1e5` where `y` itself is above it; each must give a finite output within 1% of the fp32 output under fp16 autocast, with gradients finite and within 3% of fp32, and `step()` must agree. **Six tests fail on the code before the fix and pass after** (one is the old dtype assertion, `y.dtype == float16`, changed to float32 on purpose). 6 planted bugs in the fix (autocast left on, fp32 input of the scan removed in `forward` or in `step`, gate product rounded to fp16, step path reverted, fp32 dtype fixed to float32) are all caught, after one gap (the `step` path with the scan output out of range) was closed by a test. On the T4 the 15 selected tests pass (`results/b14/job_b14b_results.json`).

Speed cost, T4, kernel scan, fp16 AMP, one training step (forward, backward, AdamW), median of 60 steps, best of two interleaved repetitions:

| shape | old | fixed | ratio | peak memory old / fixed |
|---|---|---|---|---|
| E1 (d 64, 2 layers, L 256, batch 64) | 12.52 ms | 14.05 ms | **1.12** | 199 / 219 MiB |
| E5 (d 256, 4 layers, L 512, batch 32, vocab 4096) | 102.9 ms | 121.9 ms | **1.18** | 2,028 / 2,283 MiB |

So Mamba training is 12% to 18% slower. I did not profile it: the likely part is that `out_proj` now runs in fp32 without tensor cores, plus twice the memory traffic for `y` (hypothesis, not measured). The transformer is not affected (`baseline.py` shares only `RMSNorm`, which is unchanged).

### 8.5 What is not established

- **The NaN weights (answered in 8.6 for the mechanism; the natural streak was not replayed to the end).** The diagnosis shows how one overflow makes a step non-finite (loss NaN, every gradient non-finite) and that the scaler skips such steps, so that overflow alone leaves the weights finite (at step 5,165 and for the 24 skipped steps that followed). Job I's three runs ended with NaN weights and all Adam states NaN. **How the weights became NaN after the overflow began was not observed**: the B14 run stopped at the streak, and the continuation of the old model that was meant to follow it (B14b `legacy_scratch`) did not overflow in 6,612 steps. The fix removes the trigger that was found; it is not shown that it removes every route to NaN weights.
- **E2a.** The E2a failures (loss scale collapse at steps 6,000 and 7,100 in Job I; no observed forward non-finite value) were probed with the old mixer for 6,030 steps (seed 0, job B14b `e2a_legacy`) and **did not overflow in that time**. The largest `out_proj` input rose from 5,704 (step 5,100) to 19,472 (step 6,000), 3.4 times in 900 steps, which would reach 65,504 within a few hundred more steps at that rate: this is consistent with the same cause, it is an extrapolation, not an observation. The E2a mechanism is **not diagnosed**.
- **Other fp16 tensors** near their limit were not searched for beyond the probes' tensor list (module outputs, scan inputs and outputs, gradients, the gated product). The old model's logits reach 600 to 2,700 in the Job I final models (laptop CPU fp32 replay of `ckpt.pt`), 1% to 4% of 65,504.
- One failure, one machine, one Triton version. The `fast` scan comparison on the GPU did not run. Nothing here shows that the repeated runs will be healthy; their health is checked by the rule of section 7.

### 8.6 Why the weights became NaN although the scaler skips non-finite steps (follow-up, 2026-12-15)

Question: `GradScaler` skips every step whose gradients are non-finite, yet three Job I runs ended with all-NaN weights and Adam states. Is the skip failing, or does something else write NaN? Everything below is CPU (laptop, torch 2.15, the old mixer = `legacy_mixer_forward`), `scripts/b14_replay_skip.py`, output `results/b14/skip_scale_sweep.json`.

**Measured.** From the B14 checkpoint saved at step 5,000 (healthy weights, Adam state, scaler) one optimizer step was applied at each of 15 loss scales, with the train loop's exact sequence (`scale`, `backward`, `unscale_`, `clip_grad_norm_`, `step`, `update`), fp16 autocast, a fixed batch:

| loss scale | found_inf | grads non-finite after `unscale_` | optimizer step ran | weights |
|---|---|---|---|---|
| 65,536 down to 1e-38 (11 values) | 0 | no | yes | finite |
| 1e-40, 1e-44, 1e-45, 0 | **0** | **yes (NaN)** | **yes** | **NaN, first in `embed.weight`** |

**Mechanism.** `GradScaler.unscale_` tests the scaled gradients for non-finite values and only then multiplies them by 1/scale. At a scale below 2^-128 (about 2.9e-39) 1/scale is inf in fp32. A step whose forward pass is finite has, at such a scale, scaled gradients that have all underflowed to exactly 0; the test finds nothing (found_inf = 0), then 0 * inf = NaN. The optimizer is told the step is fine and writes NaN into every weight and Adam state. After that every forward pass is NaN and every later step is skipped, which is why Adam's step counter in Job I stopped (31,948, 5,529 and 19,523) while the run continued to 50,000. The same happens with a fresh model and a random batch (job J repeats this check on the T4; the CPU result does not prove the CUDA kernels behave the same). So: **the skip works for what it checks; the failure is a gap in `GradScaler` at degenerate scales, reached because the scale was allowed to halve on every step for about 140 steps.** `clip_grad_norm_` is not involved (the NaN is there before it), nor are fp32 parameters.

**Consistent with Job I.** The three runs with NaN weights are exactly the three whose minimum loss scale was 0 (`results/e1_e2a_health.json`); the Mamba runs whose scale collapsed but stayed at or above 2.2e-16 (E2a seeds 0 and 2, E1 lr 2e-4 seed 0) kept finite weights. This is a consistency check on six runs, not an observation of the event itself.

**Not done.** A natural replay of the streak (from the saved overflow step 5,165, 140 or more skipped steps on a CPU that needs 10 to 20 seconds a step) was started and stopped by hand after several hours without output because the laptop was short of memory; it produced nothing and says nothing. What stands in its place is the sweep above and `tests/test_train.py::test_persistent_overflow_then_a_finite_step_does_not_reach_nan_weights`, which reproduces the whole chain in `train()` on the CPU (a forward pass that overflows for 200 steps, then is finite): NaN weights with the old `train.py`, finite weights with the new one.

**Fix in `mamba/train.py` (a bug that affects every model trained with the loop, the transformer included).** The loop now stops, with finite weights, when the loss scale is below 1: checked on entry and every 50 steps (from a scale of 1 it takes 128 halvings to reach the NaN regime, so a check every 50 steps cannot miss it); the last weights are evaluated and saved, a row with `stopped_loss_scale_below_1` is logged, and `train()` returns `stopped_loss_scale_below_1_at_step`. It adds no skipping of anything: a run that reaches this state is failed by the health rule (scale below 1) and says so. It does not change a run whose scale stays at 1 or above. A healthy run's scale did not go below 130 in any Job I run (transformers) or 64 (the healthy Mamba runs), so **the 12 Job I transformer runs would have been unaffected and stand**. Tests (`tests/test_train.py`): the torch behaviour itself; stop at a scale of 1e-40 with finite weights; the chain above; a healthy run is not stopped; the headroom probe reads and changes nothing. Before the fix the two behavioural tests fail (the chain test with NaN weights).

**Consequence for the record.** The three NaN-weight runs of Job I did not fail at the moment their weights became NaN: the failure is the collapse of the scale, which began at the first overflow; the NaN weights are the end state of a collapse that the old loop could not stop.

**Standalone reproduction and an existing report (2026-12-15).** `scripts/gradscaler_nan_repro.py` (30 lines, plain PyTorch, no repo imports; `python gradscaler_nan_repro.py cpu|cuda`) builds a `Linear(8, 8)`, a finite loss, a `GradScaler` with a forced `init_scale`, and prints found_inf, whether the unscaled gradients are finite, whether the optimizer step ran, and whether the parameters are finite. On the laptop CPU (torch 2.15.0, `results/b14/gradscaler_nan_repro_cpu.txt`): scales 65,536 to 1e-38 finite; **at 1e-40, 1e-45 and 0: found_inf 0, gradients non-finite after `unscale_`, step applied, parameters non-finite**. The CUDA run of the same script is in the preamble of the E5 pilot job (`kaggle/job_e5p.py`); the preamble of Job J, which was already running when this script was written, checks the same thing with the repo's Mamba model instead (`cuda_gradscaler_check` in `job_j_results.json`).
Search of the PyTorch issue tracker (`gh search issues`, read only, nothing filed or commented): **pytorch/pytorch#208063**, "`GradScaler` with `scale == 0.0` produces `NaN` gradients while leaving `found_inf == 0`, corrupting weights in `step()`", open, no comments, opened 2026-12-04 (PyTorch 2.12.0 in the report), labels "module: amp", "module: correctness (silent)". It describes the same mechanism for a scale of exactly 0.0 on the CPU kernel (`std::isfinite` of the scaled value before the multiplication by `inv_scale`) and lists repeated backoff underflowing to 0.0 as one way to get there. What it does not say, and what the measurements above show: the problem starts well before 0.0, at any scale below about 2.9e-39 (1e-40 is enough), where `1/scale` is already inf; and it gives no CUDA result. I found no other report of this; I did not search beyond a handful of queries.

**CUDA result (Job J preamble, 2026-12-15, Tesla T4, torch 2.11.0+cu130; `results/t4_job_j_rerun.json`, `cuda_gradscaler_check`).** The same check as the CPU sweep, with a fresh Mamba model and a random batch, `torch.amp.GradScaler("cuda")`, fp16 autocast, the kernel scan: scales 1.0, 1e-30, 1e-38: found_inf 0, gradients finite, step applied, parameters finite. **Scales 1e-40, 1e-45 and 0: found_inf 0, gradients non-finite after `unscale_`, step applied, parameters non-finite.** CUDA behaves exactly as the CPU does; nothing differs. (One model, one batch, one T4; the kernel that does the unscaling on CUDA was not read.)

### 8.7 Evidence from Job J that the fix was needed (added 2026-12-15)

In Job J, in a run that stayed healthy, the gated product `y * silu(z)` (the input of `out_proj`, kept in fp32 by the fix) reached **1.554 times the fp16 maximum**: E1 lr 1e-3 seed 2, `layers.1.mixer.out_proj.input`, step 28,501 (`results/e1_e2a_rerun_runs/e1_mamba_lr0.001_s2/metrics.jsonl`, `fp16_headroom` rows). Held in fp16 that tensor would have contained inf. This is the quantity that overflowed in B14, now seen at the same place in a different run, and it is measured evidence that fp16 does not have enough range there in this model, so the fix (section 8.4) was needed rather than cosmetic. **It does not show that the old code would have failed in that run**: the old code was not run on that seed, a single non-finite step is skipped by the scaler without harm (section 8.2), and the probe samples every 500 steps, so neither the peak nor the old code's behaviour is observed. Of the other runs, E2a seed 0 reached 0.677 (step 12,001) and seven runs stayed below 0.3.

# Part VI. Limitations and compute

## 17. Limitations

- **Scale.** d=64 (E1 to E4) and d=256 (E5) models, 2 to 4 layers, about 66K to 2.8M parameters; step counts far below the papers' (E1: 50,000 against the paper's 204,800, confirmed from the paper, section 6, but at batch 64 against 8, so E1 saw more sequences, 3.2M against 1.6M; warmup plus cosine against a constant learning rate). Which of these gaps explains Mamba's shortfall in C1 is **untested** (three times the steps, Amendment 15, did not bring every seed to 0.9 at L=4096: section 24).
- **Seed-to-seed variation in length generalisation.** Mamba's accuracy beyond its training length varies strongly between seeds of the same configuration: after three times the steps (Amendment 15, section 24), sequence accuracy at L=4096 was 0.612 / 1.000 / 0.419 for seeds 0 / 1 / 2, all three at 1.000 on the training length. With 3 seeds, length-generalisation numbers are therefore imprecise, and their intervals wide.
- **Seeds and statistics.** 3 seeds per cell (5 for C9), so 95% t-intervals are wide (factor 4.30 at df = 2) and only large effects can be resolved; no correction for multiple comparisons outside the single pre-registered C9 test.
- **Hardware and software.** One machine type (Tesla T4), one Triton (3.6.0), one torch (2.11.0+cu130). The kernel's launch parameters were tuned on that T4 at two shapes for the scan alone (Amendment 16, section 25); all experiments before it ran with the untuned default. The comparison with the official code used their CPU reference scan, not their GPU kernel.
- **Non-determinism.** Runs of one configuration are not reproducible bit for bit on the T4: two copies differed in training loss by up to 0.075 (Mamba) and 0.143 (transformer) within 1,000 steps (section 31). The source is not identified. Variation between seeds therefore includes run-to-run variation.
- **Numerics.** fp16 with loss scaling only (no bf16 on a T4). Two bugs (B14, B15) were found by failures; other overflow paths may exist (section 16).
- **The ceiling problem in E3.** The ablation grid ran on induction heads at 25,000 steps and lr 1e-3, where default Mamba is at 1.000, so C3 to C5 cannot be read; on Selective Copying only the all-fixed arm was run. The length evaluation (Amendment 11) was decided after seeing this; its delta observation was then tested as C9, but B and C were not.
- **C9's scope.** One task, one training length (256), one learning rate, one model size; no-delta also has 3% fewer parameters; the interval's lower end (+0.060) is close to 0.
- **E4: one format learned, one not, and no C6 reading.** Neither model learned our original MQAR-style task, at one learning rate for 30,000 steps (E4) or at three learning rates for 6,000 steps (the Amendment 13 pilot, one seed). The pilot was short, and the Zoology format (a query at every pair, a fixed training set) was not tested on a GPU; the task here is not a Zoology reproduction (section 6). No ranking of the models follows. A CPU diagnosis on 2026-12-18 (transformer only, d=64, 2 layers, 4 pairs, 3,000 steps, fp32; `scripts/mqar_format_check.py`, `results/cpu_mqar_format_check_L64.json` and `_L256.json`): at L=64 the transformer learned both our format and the Zoology format (query token accuracy 1.000, 2 of 2 seeds each); at E4's L=256 it learned the Zoology format (1.000) and not ours (0.356), **one seed**. The formats differ in three ways (queries per sequence, the value repeated after the query key, query positions), so which matters is not known, and Mamba was not tried on the CPU. E4 was then redone in the Zoology format on the T4 (Amendments 17 and 18, section 26): both models learn 4 pairs (difference not resolved) and neither learns 16 pairs, so C6 still has no reading. Which of the three format differences matters is untested; 16 pairs with more steps, width or another learning rate is untested.
- **Task formats.** Selective Copying and Induction Heads formats and step counts follow the papers only where marked confirmed in section 6; other details are marked unconfirmed there.
- **E5 learning rates.** Chosen from one-seed, 610-step pilots; a finer symmetric grid (Amendment 12) changed neither pick, but the pilots compare runs across sessions without a measure of session-to-session variation, and the transformer's next rate down missed the tie rule by 0.0003 nats. C7 is conditional on these choices.
- **MQAR learning rate.** Every 16-pair MQAR run (A19, A22, A23) used lr 3e-3, chosen on one transformer pilot run; no rate was tuned for Mamba, and the transformer's 1 of 11 in A23 suggests the rate does not suit it.
- **Not run.** E2b, E6 beyond the one measurement, C6 at 64 pairs, any claim about long-context language modelling or Mamba-2 speed.
- **Slow first run.** The first Mamba run of a Kaggle session took up to 430 s longer than later ones in the E5 pilots (cause not diagnosed; consistent with a one-time Triton compile).

## 18. Compute used

GPU seconds are sums of the scripts' own timers over runs, so two runs in parallel count twice (as in the Amendments). Kaggle's quota counts **session wall-clock**, not GPU seconds: job r used 3,696.3 s of script wall-clock on two T4s and the quota, read before (0.00 h used) and after (1.03 h = 3,708 s used), was charged 1.03 h: so a two-GPU session is charged once, by wall-clock. The last column is each job's own wall-clock timer (`total_seconds` in its `results/t4_job_*.json`), a slight undercount of the quota charge (start-up is outside it). Kaggle's remaining quota after job s: 28.63 h of the week's 30 h (2026-12-19; 1.37 h used by jobs r and s).

| Job | What | GPU seconds | GPU-h | script wall-clock (s) |
|---|---|---|---|---|
| A to E | environment, kernel tests and benchmark, planted kernel bugs, throughput | 28.2 min in total over 7 jobs (PROJECT_LOG) | 0.47 | 1,487.0 (6 of the 7 jobs; one GPU each) |
| I | E1 and E2a, 18 runs | 13,320 | 3.70 | 6,731.9 |
| J | 9 Mamba runs repeated | 8,114 | 2.25 | 4,645.6 |
| E5 pilot (e5p, e5q) | 10 runs, 610 steps | 893 + 407.3 | 0.36 | not kept + 425.4 |
| K | E4, 24 runs over three launches | 1,191.8 + 952.0 + 12,020.0 = 14,163.8 | 3.93 (cap 3.9: 0.9% over) | 605.2 + 483.0 + 6,020.4 = 7,108.6 |
| L | E3 all-fixed arm, 3 runs | 3,274.1 | 0.91 (cap 1.2) | 2,196.8 |
| M | E3 option A, 30 runs | 11,102.9 | 3.08 (cap 3.6) | 5,614.8 |
| E5 full run, 6 runs | Mamba 1e-2, transformer 3e-3, 3 seeds | 4,593.5 | 1.28 (cap 1.50) | 2,435.8 |
| length evaluation of Job M | 30 checkpoints, eval only | 198.5 | 0.055 (cap 0.20) | 211.8 |
| e5r (Amendment 12) | 4 pilot runs, 610 steps | 424.2 | 0.12 (cap 0.20) | 425.9 |
| n (Amendment 13) | MQAR pilot, 12 runs, 6,000 steps | 1,364.8 | 0.38 (cap 0.54) | 738.7 |
| o (Amendment 14) | C9, 10 runs with length evaluation | 3,898.0 | 1.08 (cap 1.22) | 1,961.0 |
| q (Amendment 15) | E1 Mamba at 150,000 steps, 3 runs | 6,840.0 | 1.90 (cap 2.12) | 4,532.9 |
| p (Amendment 16) | kernel sweep and tests, two sessions | 196.9 + 165.4 = 362.3 | 0.10 (cap 0.31) | 362.3 (one GPU per session) |
| r (Amendment 17) | E4 in the Zoology format, 10 of 12 runs | 7,320.1 | 2.03 (cap 2.0: 1.7% over) | 3,696.3 |
| s (Amendment 18) | the 2 runs job r skipped, in series on one GPU | 1,212.0 | 0.34 (cap 0.5) | 1,220.5 |
| a19 (Amendments 19, 21a) | MQAR 16-pair pilot, 3 transformer runs and 1 Mamba run, 90,000 steps, plus a 2,000-step timing run (section 27) | 8,194.3 | 2.28 (cap 8,700 s wall-clock) | 6,181.3 (Kaggle charge: session 6,182.0 s) |
| a22 (Amendment 22) | C6 at 16 pairs, 3 Mamba and 3 transformer runs, 90,000 steps, in pairs on two GPUs (section 30) | 12,393.6 | 3.44 (cap 9,000 s wall-clock) | 6,588.0 (Kaggle charge: session 6,588.6 s) |
| total of the rows above | | | **27.7** | **56,564.6 = 15.7 h** (e5p not kept) |
| pa23 (before Amendment 23) | packing, 64-pair timing and determinism probes, both GPUs (section 31) | not summed (concurrent copies) | | 242.1 (session) |
| ssdt (Amendment 24) | SSD tile sweep, one GPU (section 32) | 791.2 | 0.22 (cap 0.7) | 791.4 (session) |
| a23s1, a23s2 (Amendment 23) | 22 runs packed 3 per T4, two sessions (section 31) | not summed (3 runs share a GPU; script timers 94,264.0 s) | | 10,561.4 + 6,428.7 = 16,990.1 (cap 25,200 s with start-up allowances: 17,350.1 used) |
| total wall-clock, all rows | | | | **74,588.2 = 20.7 h** |

Also on 2026-12-25, not in the totals (their two GPUs ran different work at once, so GPU seconds were not summed): jobs ssd and ssdb, the SSD kernel's four runs (section 29), script wall-clock 197.7 + 235.9 + 42.2 + 246.1 = 721.9 s, Kaggle charge at most about 0.26 h (0.14 h for runs 1 and 2 from quota readings; runs 3 and 4 from session length). Also run on 2026-12-25, without GPU: jobs abl0 and abl1 (Amendments 20, 21b; section 28), CPU-only Kaggle sessions of 6,162.7 s and 6,397.5 s, not charged to the GPU quota. Also without GPU: jobs abl2 to abl7 (Amendment 25, section 33), six CPU-only sessions of 5,601.4 to 6,735.7 s, not charged.

Not tabulated (times not kept in a table here): the learnability check, Amendment 2 runs and the B14 diagnosis jobs (F, G, H, B14, B14b; the B14 pair had a 0.5 GPU-h budget). 
