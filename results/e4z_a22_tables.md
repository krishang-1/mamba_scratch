# Amendment 22: C6 in the Zoology format, lr 3e-3, 90,000 steps, seeds 1 to 3

## 16 pairs: C6 rule (17c): **against**

| seed | Mamba seq acc (token acc) | transformer seq acc (token acc) | Mamba min loss scale | transformer min loss scale | both healthy |
|---|---|---|---|---|---|
| 1 | 0.997 (1.000) | 0.000 (0.277) | 1024 | 128 | yes |
| 2 | 0.000 (0.274) | 1.000 (1.000) | 4096 | 32768 | yes |
| 3 | 0.974 (0.998) | 0.000 (0.279) | 1024 | 128 | yes |

Paired sequence accuracy difference, Mamba minus transformer: +0.324 +- 2.848 (95% t, n = 3): not resolved (interval includes 0)

Paired token accuracy difference, Mamba minus transformer: +0.239 +- 2.075 (95% t, n = 3): not resolved (interval includes 0)

Status: all runs healthy

## 64 pairs: not run (budget rule (an earlier step was not run); budget rule (probe))

