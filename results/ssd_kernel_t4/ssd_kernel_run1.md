# SSD kernel on Kaggle (job ssd, commit bcb0de4c68891a7086d20b5c1849d9bde7bf7ee8)

GPU: Tesla T4, Tesla T4 (sm_75); torch 2.11.0+cu130, CUDA 13.0, Triton 3.6.0, Python 3.13.16; 4 CPUs. One session, one machine.

## Tests (tests/test_ssd_kernel.py, tolerances as committed)

| run | total | passed | failed | errors | skipped | seconds |
|---|---|---|---|---|---|---|
| first | 39 | 27 | 11 | 0 | 1 | 103 |

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape2-False-True]` (failure): AssertionError: A: nan
assert nan < 0.0001
 +  where nan = rel(tensor([0.], device='cuda:0', dtype=torch.float64), tensor([0.], device='cuda:0', dtype=torch.float64))
 +    where tensor([0.], device='cuda:0', dtype=torch.float64) = <built-in method double of Tensor object at 0x7adfc063ffc0>()
 +    

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape2-False-False]` (failure): AssertionError: A: nan
assert nan < 0.0001
 +  where nan = rel(tensor([0.], device='cuda:0', dtype=torch.float64), tensor([0.], device='cuda:0', dtype=torch.float64))
 +    where tensor([0.], device='cuda:0', dtype=torch.float64) = <built-in method double of Tensor object at 0x7adfc063e7b0>()
 +    

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape4-True-True]` (failure): triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 115712, Hardware limit: 65536. Reducing block sizes or `num_stages` may help.

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape4-True-False]` (failure): triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 115712, Hardware limit: 65536. Reducing block sizes or `num_stages` may help.

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape4-False-True]` (failure): triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 115712, Hardware limit: 65536. Reducing block sizes or `num_stages` may help.

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape4-False-False]` (failure): triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 115712, Hardware limit: 65536. Reducing block sizes or `num_stages` may help.

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape5-True-True]` (failure): triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 92672, Hardware limit: 65536. Reducing block sizes or `num_stages` may help.

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape5-True-False]` (failure): triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 92672, Hardware limit: 65536. Reducing block sizes or `num_stages` may help.

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape5-False-True]` (failure): triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 92672, Hardware limit: 65536. Reducing block sizes or `num_stages` may help.

- not passed: `tests.test_ssd_kernel::test_fp32_matches_fp64_ssd_scan[shape5-False-False]` (failure): triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 92672, Hardware limit: 65536. Reducing block sizes or `num_stages` may help.

- not passed: `tests.test_ssd_kernel::test_chunk_size_does_not_change_results` (failure): triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 83456, Hardware limit: 65536. Reducing block sizes or `num_stages` may help.

## Planted bugs (scripts/ssd_kernel_mutants.py, one at a time in a scratch copy, pytest -x on the test file)

**Count not meaningful:** the unchanged code did not pass every test.
Caught 35 of 35; survived 0; not run 0; caught by timeout 0.
Of the caught, 1 stopped at the same failure as the unchanged code (undetermined); **caught by a test the unchanged code passes: 34 of 35**.
- undetermined: B padding loads 1

## Benchmark (fp32, b -, h -, p -, d = h p = -, chunk -; median of - after - warm-ups, ms)

SSD and Mamba-1 are different layers at equal state size (b x d x n), not equivalent computations.

| pass | n | L | ssd_torch | ssd_kernel | mamba1_kernel | torch / kernel | peak extra MiB (torch, kernel, mamba1) |
|---|---|---|---|---|---|---|---|
