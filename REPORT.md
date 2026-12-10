# Report

Only the method section for the reference implementation exists so far.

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
$\varphi(z) = (ze^z - (e^z-1))/z^2$, which cancels badly near 0, so below $|z|=0.2$ a Taylor series (terms up to $z^{11}$) is used. An earlier version stopped at $z^7$; that left a relative error of about
$10^{-11}$ just inside the switch and showed up as a $6\times10^{-13}$ error in the ZOH $\partial L/\partial A$ (found in review).
Test `test_phi_is_accurate_elementwise` covers both branches and the join.

### 2.3 Memory

Only the state at the start of each chunk is saved; backward recomputes a chunk's states from it, and hands
$a_0\lambda_0$ (its $\partial L/\partial h_0$) to the previous chunk as the extra gradient on that chunk's last state.
The recurrence is not inverted to recover old states (dividing by a small $a_t$ amplifies rounding).
A first version kept the boundary states as views of whole chunk tensors, which held every state alive during
the forward pass (found in review; fixed with `.clone()`, checked by `test_chunk_boundary_states_do_not_pin_whole_chunks`).
Forward and backward do still create $O(b\cdot K\cdot d\cdot n)$ temporaries per chunk. **Peak memory (forward + backward) was not measured on
any device**; only the bytes saved for backward were, with `saved_tensors_hooks` (b=2, l=512, d=32, n=16, fp32; storing every state would be 2.10 MB):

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
Bugs planted one at a time in a scratch copy (`notes/plant_scan.py`, not committed): 38, all caught. Six further mutants were
discarded as no-ops or equivalent (listed in that script; e.g. Python slices clamp, autograd casts returned gradient dtypes itself).

### 2.5 CPU timing (forward + backward, b=1, d=128, n=16, 8 logical cores; median of 3, `scripts/bench_cpu_scan.py`)

| L | reference | fast (chunk 64) | ratio |
|---|---|---|---|
| 256 | 0.141 s | 0.032 s | 4.4x |
| 1024 | 1.021 s | 0.126 s | 8.1x |
| 4096 | 5.083 s | 0.626 s | 8.1x |

Chunk sweep at L=4096 (median of 3, [min, max] in `notes/bench_cpu_scan.json`): 8: 1.28 s, 16: 0.95, 32: 0.72, 64: 0.57,
128: 0.63, 256: 0.68, 512: 0.95. Small chunks (8-16) and 512 are clearly slower; **64, 128 and 256 are not resolved** from each other
(the repeat spreads overlap; the same L=4096, chunk-64 configuration gave 0.63 s in the first table and 0.57 s in the sweep).
64 is kept as the default because it is the lowest median, not because it is shown to be best. The ratios above are single
runs of 3 repeats without a confidence interval. CPU only; the best chunk on a T4 is not known.
