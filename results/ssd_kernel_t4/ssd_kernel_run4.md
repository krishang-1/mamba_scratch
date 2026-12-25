# SSD kernel on Kaggle (job ssd, commit 6b1d0bbfdda9c049984a6b5bd1ddf669697adcff)

GPU: Tesla T4, Tesla T4 (sm_75); torch 2.11.0+cu130, CUDA 13.0, Triton 3.6.0, Python 3.13.16; 4 CPUs. One session, one machine.

## Tests (tests/test_ssd_kernel.py, tolerances as committed)

| run | total | passed | failed | errors | skipped | seconds |
|---|---|---|---|---|---|---|
| first | 39 | 38 | 0 | 0 | 1 | 70 |

## Planted bugs (scripts/ssd_kernel_mutants.py, one at a time in a scratch copy, pytest -x on the test file)

Caught 49 of 49; survived 0; not run 0; caught by timeout 0.

## Benchmark (fp32, b 2, h 8, p 64, d = h p = 512, chunk 64; median of 20 after 3 warm-ups, ms)

SSD and Mamba-1 are different layers at equal state size (b x d x n), not equivalent computations.

| pass | n | L | ssd_torch | ssd_kernel | mamba1_kernel | torch / kernel | peak extra MiB (torch, kernel, mamba1) |
|---|---|---|---|---|---|---|---|
| fwd | 16 | 256 | 1.968 | 0.421 | 0.421 | 4.67 | 10.9, 1.6, 1.3 |
| fwd | 16 | 1024 | 2.039 | 0.482 | 1.496 | 4.23 | 43.5, 6.2, 5.1 |
| fwd | 16 | 4096 | 3.044 | 0.946 | 2.760 | 3.22 | 171.3, 24.4, 20.1 |
| fwd | 64 | 256 | 1.937 | 0.724 | 1.176 | 2.68 | 15.9, 3.5, 2.2 |
| fwd | 64 | 1024 | 2.152 | 1.915 | 3.074 | 1.12 | 61.7, 12.6, 8.2 |
| fwd | 64 | 4096 | 3.881 | 6.890 | 8.872 | 0.56 | 243.8, 48.8, 32.2 |
| fwd+bwd | 16 | 256 | 4.740 | 1.588 | 2.555 | 2.98 | 10.9, 8.1, 8.6 |
| fwd+bwd | 16 | 1024 | 4.811 | 3.118 | 8.031 | 1.54 | 43.5, 32.5, 21.5 |
| fwd+bwd | 16 | 4096 | 8.115 | 5.268 | 16.822 | 1.54 | 171.3, 126.5, 73.3 |
| fwd+bwd | 64 | 256 | 4.461 | 2.092 | 4.797 | 2.13 | 15.9, 14.6, 22.4 |
| fwd+bwd | 64 | 1024 | 4.866 | 6.201 | 12.347 | 0.78 | 61.7, 53.6, 38.1 |
| fwd+bwd | 64 | 4096 | 11.655 | 14.627 | 34.627 | 0.80 | 243.8, 211.3, 101.1 |
