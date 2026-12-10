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
