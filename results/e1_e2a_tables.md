# E1 and E2a tables (3 seeds; 95% t-intervals, df = 2, factor 4.303; an interval can extend outside [0, 1], it is not a probability interval)

## E1 accuracy by evaluation length, mean +- half-width (per-seed values 0 / 1 / 2 below each mean)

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

## E1 seed-paired difference, Mamba (lr 0.0002) minus transformer (lr 0.0002), accuracy

| L | mean difference | +- half-width | reading |
|---|---|---|---|
| 256 | -0.301 | 1.365 | not resolved (interval includes 0) |
| 512 | -0.130 | 1.212 | not resolved (interval includes 0) |
| 1024 | +0.257 | 1.002 | not resolved (interval includes 0) |
| 2048 | +0.550 | 1.210 | not resolved (interval includes 0) |
| 4096 | +0.542 | 1.149 | not resolved (interval includes 0) |
| 8192 | +0.405 | 1.014 | not resolved (interval includes 0) |
| 16384 | +0.319 | 0.957 | not resolved (interval includes 0) |

## E2a selective copying L=512, 40,000 steps, sequence accuracy on 1,024 sequences (lr 1e-3)

| model | seed 0 | seed 1 | seed 2 | mean +- half-width |
|---|---|---|---|---|
| mamba | 0.000 | 1.000 | 0.000 | 0.333 +- 1.434 |
| transformer | 0.993 | 0.971 | 0.982 | 0.982 +- 0.028 |

Exploratory paired difference (Mamba minus transformer): -0.649 +- 1.459, not resolved (interval includes 0).
