# SSD benchmark, two runs: A = results/ssd_kernel_t4/run2/bench_ssd.json, B = results/ssd_kernel_t4/run3_bench/bench_ssd.json (median ms)

| pass | n | L | backend | A | B | B / A |
|---|---|---|---|---|---|---|
| fwd | 16 | 256 | mamba1_kernel | 0.425 | 0.430 | 1.012 |
| fwd | 16 | 256 | ssd_kernel | 0.370 | 0.384 | 1.036 |
| fwd | 16 | 256 | ssd_torch | 1.942 | 2.004 | 1.032 |
| fwd | 16 | 1024 | mamba1_kernel | 1.503 | 1.505 | 1.001 |
| fwd | 16 | 1024 | ssd_kernel | 0.489 | 0.505 | 1.032 |
| fwd | 16 | 1024 | ssd_torch | 2.055 | 2.196 | 1.068 |
| fwd | 16 | 4096 | mamba1_kernel | 2.834 | 2.712 | 0.957 |
| fwd | 16 | 4096 | ssd_kernel | 0.949 | 0.894 | 0.942 |
| fwd | 16 | 4096 | ssd_torch | 3.404 | 2.842 | 0.835 |
| fwd | 64 | 256 | mamba1_kernel | 1.183 | 1.186 | 1.002 |
| fwd | 64 | 256 | ssd_kernel | 0.713 | 0.719 | 1.010 |
| fwd | 64 | 256 | ssd_torch | 1.930 | 2.031 | 1.052 |
| fwd | 64 | 1024 | mamba1_kernel | 4.346 | 3.031 | 0.697 |
| fwd | 64 | 1024 | ssd_kernel | 1.894 | 1.923 | 1.015 |
| fwd | 64 | 1024 | ssd_torch | 2.150 | 2.146 | 0.998 |
| fwd | 64 | 4096 | mamba1_kernel | 8.895 | 8.902 | 1.001 |
| fwd | 64 | 4096 | ssd_kernel | 6.879 | 6.902 | 1.003 |
| fwd | 64 | 4096 | ssd_torch | 3.908 | 3.878 | 0.992 |
| fwd+bwd | 16 | 256 | mamba1_kernel | 2.538 | 2.555 | 1.007 |
| fwd+bwd | 16 | 256 | ssd_kernel | 1.583 | 1.711 | 1.080 |
| fwd+bwd | 16 | 256 | ssd_torch | 4.466 | 4.858 | 1.088 |
| fwd+bwd | 16 | 1024 | mamba1_kernel | 8.831 | 8.948 | 1.013 |
| fwd+bwd | 16 | 1024 | ssd_kernel | 3.087 | 3.109 | 1.007 |
| fwd+bwd | 16 | 1024 | ssd_torch | 4.794 | 5.191 | 1.083 |
| fwd+bwd | 16 | 4096 | mamba1_kernel | 16.888 | 16.778 | 0.993 |
| fwd+bwd | 16 | 4096 | ssd_kernel | 5.297 | 5.111 | 0.965 |
| fwd+bwd | 16 | 4096 | ssd_torch | 7.995 | 7.867 | 0.984 |
| fwd+bwd | 64 | 256 | mamba1_kernel | 4.806 | 4.803 | 0.999 |
| fwd+bwd | 64 | 256 | ssd_kernel | 2.141 | 2.151 | 1.005 |
| fwd+bwd | 64 | 256 | ssd_torch | 4.600 | 4.801 | 1.044 |
| fwd+bwd | 64 | 1024 | mamba1_kernel | 13.294 | 12.032 | 0.905 |
| fwd+bwd | 64 | 1024 | ssd_kernel | 6.379 | 6.395 | 1.003 |
| fwd+bwd | 64 | 1024 | ssd_torch | 5.276 | 5.191 | 0.984 |
| fwd+bwd | 64 | 4096 | mamba1_kernel | 34.588 | 34.519 | 0.998 |
| fwd+bwd | 64 | 4096 | ssd_kernel | 15.901 | 15.630 | 0.983 |
| fwd+bwd | 64 | 4096 | ssd_torch | 11.664 | 11.442 | 0.981 |

Largest |B / A - 1|: 0.303

## Kernel speed-up over ssd_torch (ssd_torch ms / kernel ms)

| pass | n | L | run A | run B |
|---|---|---|---|---|
| fwd | 16 | 256 | 5.24 | 5.22 |
| fwd | 16 | 1024 | 4.20 | 4.35 |
| fwd | 16 | 4096 | 3.59 | 3.18 |
| fwd | 64 | 256 | 2.71 | 2.82 |
| fwd | 64 | 1024 | 1.14 | 1.12 |
| fwd | 64 | 4096 | 0.57 | 0.56 |
| fwd+bwd | 16 | 256 | 2.82 | 2.84 |
| fwd+bwd | 16 | 1024 | 1.55 | 1.67 |
| fwd+bwd | 16 | 4096 | 1.51 | 1.54 |
| fwd+bwd | 64 | 256 | 2.15 | 2.23 |
| fwd+bwd | 64 | 1024 | 0.83 | 0.81 |
| fwd+bwd | 64 | 4096 | 0.73 | 0.73 |
