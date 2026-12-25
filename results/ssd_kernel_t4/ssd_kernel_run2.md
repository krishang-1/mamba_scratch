# SSD kernel on Kaggle (job ssd, commit 5478d3dea479fbe20e6fc71ee330918667d8997d)

GPU: Tesla T4, Tesla T4 (sm_75); torch 2.11.0+cu130, CUDA 13.0, Triton 3.6.0, Python 3.13.16; 4 CPUs. One session, one machine.

## Tests (tests/test_ssd_kernel.py, tolerances as committed)

| run | total | passed | failed | errors | skipped | seconds |
|---|---|---|---|---|---|---|
| first | 39 | 37 | 1 | 0 | 1 | 71 |

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape2-False-True]` (failure): AssertionError: A: inf
assert inf < 0.0001
 +  where inf = err(tensor([1.2479e-10], device='cuda:0', dtype=torch.float64), tensor([0.], device='cuda:0', dtype=torch.float64))
 +    where tensor([1.2479e-10], device='cuda:0', dtype=torch.float64) = <built-in method double of Tensor object at 0x7a0744

## Planted bugs (scripts/ssd_kernel_mutants.py, one at a time in a scratch copy, pytest -x on the test file)

**Count not meaningful:** the unchanged code did not pass every test.
Caught 46 of 46; survived 0; not run 0; caught by timeout 0.
Of the caught, 6 stopped at the same failure as the unchanged code (undetermined); **caught by a test the unchanged code passes: 40 of 46**.
- undetermined: F1 only the first row block; F1 p block offset dropped in the store; mask uses block-local indices; F3 row and p block swapped; B3r dC partial in p block 0 only; torch: dC of p block 0 only

## Benchmark (fp32, b 2, h 8, p 64, d = h p = 512, chunk 64; median of 20 after 3 warm-ups, ms)

SSD and Mamba-1 are different layers at equal state size (b x d x n), not equivalent computations.

| pass | n | L | ssd_torch | ssd_kernel | mamba1_kernel | torch / kernel | peak extra MiB (torch, kernel, mamba1) |
|---|---|---|---|---|---|---|---|
| fwd | 16 | 256 | 1.942 | 0.370 | 0.425 | 5.24 | 10.9, 1.6, 1.3 |
| fwd | 16 | 1024 | 2.055 | 0.489 | 1.503 | 4.20 | 43.5, 6.2, 5.1 |
| fwd | 16 | 4096 | 3.404 | 0.949 | 2.834 | 3.59 | 171.3, 24.4, 20.1 |
| fwd | 64 | 256 | 1.930 | 0.713 | 1.183 | 2.71 | 15.9, 3.5, 2.2 |
| fwd | 64 | 1024 | 2.150 | 1.894 | 4.346 | 1.14 | 61.7, 12.6, 8.2 |
| fwd | 64 | 4096 | 3.908 | 6.879 | 8.895 | 0.57 | 243.8, 48.8, 32.2 |
| fwd+bwd | 16 | 256 | 4.466 | 1.583 | 2.538 | 2.82 | 10.9, 8.1, 8.6 |
| fwd+bwd | 16 | 1024 | 4.794 | 3.087 | 8.831 | 1.55 | 43.5, 32.5, 21.5 |
| fwd+bwd | 16 | 4096 | 7.995 | 5.297 | 16.888 | 1.51 | 171.3, 126.5, 73.3 |
| fwd+bwd | 64 | 256 | 4.600 | 2.141 | 4.806 | 2.15 | 15.9, 14.6, 22.4 |
| fwd+bwd | 64 | 1024 | 5.276 | 6.379 | 13.294 | 0.83 | 61.7, 53.6, 38.1 |
| fwd+bwd | 64 | 4096 | 11.664 | 15.901 | 34.588 | 0.73 | 243.8, 211.3, 101.1 |
