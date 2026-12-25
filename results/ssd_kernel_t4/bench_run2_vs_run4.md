# SSD benchmark, two runs: A = run2, B = run4 (median ms)

| pass | n | L | backend | A | B | B / A |
|---|---|---|---|---|---|---|
| fwd | 16 | 256 | mamba1_kernel | 0.425 | 0.421 | 0.989 |
| fwd | 16 | 256 | ssd_kernel | 0.370 | 0.421 | 1.137 |
| fwd | 16 | 256 | ssd_torch | 1.942 | 1.968 | 1.013 |
| fwd | 16 | 1024 | mamba1_kernel | 1.503 | 1.496 | 0.996 |
| fwd | 16 | 1024 | ssd_kernel | 0.489 | 0.482 | 0.985 |
| fwd | 16 | 1024 | ssd_torch | 2.055 | 2.039 | 0.992 |
| fwd | 16 | 4096 | mamba1_kernel | 2.834 | 2.760 | 0.974 |
| fwd | 16 | 4096 | ssd_kernel | 0.949 | 0.946 | 0.996 |
| fwd | 16 | 4096 | ssd_torch | 3.404 | 3.044 | 0.894 |
| fwd | 64 | 256 | mamba1_kernel | 1.183 | 1.176 | 0.993 |
| fwd | 64 | 256 | ssd_kernel | 0.713 | 0.724 | 1.016 |
| fwd | 64 | 256 | ssd_torch | 1.930 | 1.937 | 1.004 |
| fwd | 64 | 1024 | mamba1_kernel | 4.346 | 3.074 | 0.707 |
| fwd | 64 | 1024 | ssd_kernel | 1.894 | 1.915 | 1.011 |
| fwd | 64 | 1024 | ssd_torch | 2.150 | 2.152 | 1.001 |
| fwd | 64 | 4096 | mamba1_kernel | 8.895 | 8.872 | 0.997 |
| fwd | 64 | 4096 | ssd_kernel | 6.879 | 6.890 | 1.002 |
| fwd | 64 | 4096 | ssd_torch | 3.908 | 3.881 | 0.993 |
| fwd+bwd | 16 | 256 | mamba1_kernel | 2.538 | 2.555 | 1.007 |
| fwd+bwd | 16 | 256 | ssd_kernel | 1.583 | 1.588 | 1.003 |
| fwd+bwd | 16 | 256 | ssd_torch | 4.466 | 4.740 | 1.061 |
| fwd+bwd | 16 | 1024 | mamba1_kernel | 8.831 | 8.031 | 0.909 |
| fwd+bwd | 16 | 1024 | ssd_kernel | 3.087 | 3.118 | 1.010 |
| fwd+bwd | 16 | 1024 | ssd_torch | 4.794 | 4.811 | 1.004 |
| fwd+bwd | 16 | 4096 | mamba1_kernel | 16.888 | 16.822 | 0.996 |
| fwd+bwd | 16 | 4096 | ssd_kernel | 5.297 | 5.268 | 0.995 |
| fwd+bwd | 16 | 4096 | ssd_torch | 7.995 | 8.115 | 1.015 |
| fwd+bwd | 64 | 256 | mamba1_kernel | 4.806 | 4.797 | 0.998 |
| fwd+bwd | 64 | 256 | ssd_kernel | 2.141 | 2.092 | 0.977 |
| fwd+bwd | 64 | 256 | ssd_torch | 4.600 | 4.461 | 0.970 |
| fwd+bwd | 64 | 1024 | mamba1_kernel | 13.294 | 12.347 | 0.929 |
| fwd+bwd | 64 | 1024 | ssd_kernel | 6.379 | 6.201 | 0.972 |
| fwd+bwd | 64 | 1024 | ssd_torch | 5.276 | 4.866 | 0.922 |
| fwd+bwd | 64 | 4096 | mamba1_kernel | 34.588 | 34.627 | 1.001 |
| fwd+bwd | 64 | 4096 | ssd_kernel | 15.901 | 14.627 | 0.920 |
| fwd+bwd | 64 | 4096 | ssd_torch | 11.664 | 11.655 | 0.999 |

Largest |B / A - 1|: 0.293

## Kernel speed-up over ssd_torch (ssd_torch ms / kernel ms)

| pass | n | L | run A | run B |
|---|---|---|---|---|
| fwd | 16 | 256 | 5.24 | 4.67 |
| fwd | 16 | 1024 | 4.20 | 4.23 |
| fwd | 16 | 4096 | 3.59 | 3.22 |
| fwd | 64 | 256 | 2.71 | 2.68 |
| fwd | 64 | 1024 | 1.14 | 1.12 |
| fwd | 64 | 4096 | 0.57 | 0.56 |
| fwd+bwd | 16 | 256 | 2.82 | 2.98 |
| fwd+bwd | 16 | 1024 | 1.55 | 1.54 |
| fwd+bwd | 16 | 4096 | 1.51 | 1.54 |
| fwd+bwd | 64 | 256 | 2.15 | 2.13 |
| fwd+bwd | 64 | 1024 | 0.83 | 0.78 |
| fwd+bwd | 64 | 4096 | 0.73 | 0.80 |
