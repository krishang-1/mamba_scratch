# Amendment 4 rerun: Mamba with the B14 fix, Job I transformers (3 seeds; 95% t-intervals, df = 2, factor 4.303)

## Numerical health and fp16 headroom per rerun Mamba run

Failed = non-finite parameters or loss scale below 1 at a logged point. Headroom = largest |value| of an fp16 tensor over the probes (every 500 steps) as a fraction of 65,504; flagged above 0.5. The fp32 column is the largest fp32 tensor (module outputs, input of `out_proj`) in the same units: above 1.0 means it would not have fitted in fp16.

| run | failed | why | min loss scale | stopped at step | max fp16 fraction | headroom flag | max fp32 fraction of the fp16 limit | final eval seq acc |
|---|---|---|---|---|---|---|---|---|
| e1_mamba_lr0.0002_s0 | no | - | 1.6e+04 | - | 0.007 (logits, step 49501) | no | 0.019 (layers.1.mixer.ssm, step 44501) | 1.000 |
| e1_mamba_lr0.0002_s1 | no | - | 3.3e+04 | - | 0.009 (logits, step 49501) | no | 0.005 (layers.1.mixer.ssm, step 43001) | 1.000 |
| e1_mamba_lr0.0002_s2 | no | - | 1.6e+04 | - | 0.008 (logits, step 49501) | no | 0.023 (layers.1.mixer.out_proj.input, step 49001) | 1.000 |
| e1_mamba_lr0.001_s0 | no | - | 4.1e+03 | - | 0.034 (logits, step 49501) | no | 0.008 (layers.1.mixer.out_proj.input, step 28501) | 1.000 |
| e1_mamba_lr0.001_s1 | no | - | 2e+03 | - | 0.067 (logits, step 49501) | no | 0.283 (layers.1.mixer.ssm, step 26501) | 1.000 |
| e1_mamba_lr0.001_s2 | no | - | 5.1e+02 | - | 0.033 (logits, step 49501) | no | 1.554 (layers.1.mixer.out_proj.input, step 28501) | 1.000 |
| e2a_mamba_lr0.001_s0 | no | - | 64 | - | 0.001 (layers.1.mixer.conv1d, step 20001) | no | 0.677 (layers.1.mixer.out_proj.input, step 12001) | 1.000 |
| e2a_mamba_lr0.001_s1 | no | - | 64 | - | 0.001 (layers.1.mixer.conv1d, step 6001) | no | 0.098 (layers.1.mixer.out_proj.input, step 15001) | 1.000 |
| e2a_mamba_lr0.001_s2 | no | - | 1.3e+02 | - | 0.001 (layers.1.mixer.conv1d, step 10501) | no | 0.110 (layers.1.mixer.out_proj.input, step 6501) | 1.000 |

## E1 accuracy by evaluation length (per-seed values 0 / 1 / 2 under each mean)

| model, lr | L=256 | L=512 | L=1024 | L=2048 | L=4096 | L=8192 | L=16384 |
|---|---|---|---|---|---|---|---|
| mamba (rerun), 0.0002 | 1.000 +- 0.000 | 1.000 +- 0.000 | 0.999 +- 0.006 | 0.947 +- 0.115 | 0.812 +- 0.235 | 0.580 +- 0.356 | 0.358 +- 0.228 |
| per seed | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 1.000 / 0.996 / 1.000 | 0.914 / 0.928 / 1.000 | 0.714 / 0.821 / 0.902 | 0.475 / 0.521 / 0.743 | 0.304 / 0.308 / 0.464 |
| mamba (rerun), 0.001 (better lr) | 1.000 +- 0.000 | 1.000 +- 0.000 | 0.993 +- 0.029 | 0.902 +- 0.337 | 0.733 +- 0.588 | 0.554 +- 0.784 | 0.431 +- 0.975 |
| per seed | 1.000 / 1.000 / 1.000 | 1.000 / 1.000 / 1.000 | 0.979 / 1.000 / 1.000 | 0.745 / 0.973 / 0.987 | 0.473 / 0.935 / 0.793 | 0.261 / 0.888 / 0.513 | 0.143 / 0.878 / 0.272 |
| transformer (Job I), 0.0002 (better lr) | 0.990 +- 0.045 | 0.820 +- 0.326 | 0.426 +- 0.909 | 0.105 +- 0.164 | 0.063 +- 0.020 | 0.067 +- 0.001 | 0.078 +- 0.032 |
| per seed | 0.969 / 1.000 / 1.000 | 0.972 / 0.738 / 0.751 | 0.840 / 0.293 / 0.146 | 0.182 / 0.072 / 0.062 | 0.071 / 0.056 / 0.062 | 0.066 / 0.067 / 0.067 | 0.079 / 0.064 / 0.090 |
| transformer (Job I), 0.001 | 0.382 +- 1.275 | 0.369 +- 1.254 | 0.257 +- 0.763 | 0.121 +- 0.204 | 0.076 +- 0.027 | 0.074 +- 0.040 | 0.068 +- 0.016 |
| per seed | 0.975 / 0.082 / 0.090 | 0.952 / 0.080 / 0.075 | 0.611 / 0.077 / 0.081 | 0.216 / 0.077 / 0.070 | 0.083 / 0.082 / 0.063 | 0.059 / 0.072 / 0.091 | 0.062 / 0.075 / 0.067 |

## C1

Literal output of the criterion: **against** (Mamba at L=4096 per seed: {0: 0.47265625, 1: 0.9345703125, 2: 0.79296875}; paired difference +0.671 +- 0.607, first is larger).

**Reading under rule 4a: against**

## E2a (selective copying L=512, 40,000 steps, sequence accuracy on 1,024 sequences)

| model | seed 0 | seed 1 | seed 2 | mean +- half-width |
|---|---|---|---|---|
| mamba (rerun) | 1.000 | 1.000 | 1.000 | 1.000 +- 0.000 |
| transformer (Job I) | 0.993 | 0.971 | 0.982 | 0.982 +- 0.028 |

Exploratory paired difference (Mamba rerun minus transformer, no criterion attached): +0.018 +- 0.028, not resolved (interval includes 0).

## C2

Literal output: **necessary condition of C2 met (default Mamba sequence accuracy >= 0.9 in all 3 seeds); C2 itself not assessed until the all-fixed arm (E3) is run**

**Reading under rule 4a: necessary condition of C2 met (default Mamba sequence accuracy >= 0.9 in all 3 seeds); C2 itself not assessed until the all-fixed arm (E3) is run**

## Pre-fix Mamba runs of Job I, for comparison only (not pooled; most of them failed numerically)

| run | failed (Job I) | L=4096 acc (E1) or seq acc (E2a) |
|---|---|---|
| e1_mamba_lr0.0002_s0 | yes | 0.957 |
| e1_mamba_lr0.0002_s1 | no | 0.780 |
| e1_mamba_lr0.0002_s2 | yes | 0.078 |
| e1_mamba_lr0.001_s0 | no | 0.529 |
| e1_mamba_lr0.001_s1 | yes | 0.059 |
| e1_mamba_lr0.001_s2 | yes | 0.078 |
| e2a_mamba_lr0.001_s0 | yes | 0.000 |
| e2a_mamba_lr0.001_s1 | no | 1.000 |
| e2a_mamba_lr0.001_s2 | yes | 0.000 |
