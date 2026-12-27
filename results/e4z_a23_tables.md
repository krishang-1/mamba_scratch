# Amendment 23: learning success at 16 pairs, 11 seeds per model (seeds 4 to 14)

**resolved: the success rates differ (Fisher two-sided p = 0.0237, alpha 0.05)**

| seed | model | scored seq acc (token) | learned | early stop at | first check >= 0.9 | steps done | healthy |
|---|---|---|---|---|---|---|---|
| 4 | mamba | 0.000 (0.281) | no | - | never | 90000 | yes |
| 4 | transformer | 0.000 (0.276) | no | - | never | 90000 | yes |
| 5 | mamba | 0.997 (1.000) | yes | 77500 | 40000 | 77500 | yes |
| 5 | transformer | 0.000 (0.276) | no | - | never | 90000 | yes |
| 6 | mamba | 0.992 (0.999) | yes | 82500 | 50000 | 82500 | yes |
| 6 | transformer | 0.000 (0.273) | no | - | never | 90000 | yes |
| 7 | mamba | 0.991 (0.999) | yes | 62500 | 57500 | 62500 | yes |
| 7 | transformer | 1.000 (1.000) | yes | 22500 | 20000 | 22500 | yes |
| 8 | mamba | 0.991 (0.999) | yes | 75000 | 42500 | 75000 | yes |
| 8 | transformer | 0.000 (0.272) | no | - | never | 90000 | yes |
| 9 | mamba | 0.994 (1.000) | yes | 65000 | 40000 | 65000 | yes |
| 9 | transformer | 0.000 (0.277) | no | - | never | 90000 | yes |
| 10 | mamba | 0.000 (0.281) | no | - | never | 90000 | yes |
| 10 | transformer | 0.000 (0.278) | no | - | never | 90000 | yes |
| 11 | mamba | 0.000 (0.284) | no | - | never | 90000 | yes |
| 11 | transformer | 0.000 (0.279) | no | - | never | 90000 | yes |
| 12 | mamba | 1.000 (1.000) | yes | 30000 | 17500 | 30000 | yes |
| 12 | transformer | 0.000 (0.277) | no | - | never | 90000 | yes |
| 13 | mamba | 0.000 (0.276) | no | - | never | 90000 | yes |
| 13 | transformer | 0.000 (0.274) | no | - | never | 90000 | yes |
| 14 | mamba | 0.991 (0.999) | yes | 30000 | 17500 | 30000 | yes |
| 14 | transformer | 0.000 (0.280) | no | - | never | 90000 | yes |

| model | finished | learned | success rate (Clopper-Pearson 95%) | mean scored seq acc | median first check >= 0.9 (learned runs) |
|---|---|---|---|---|---|
| mamba | 11 of 11 | 7 | 0.636 (0.308 to 0.891) | 0.632 | 40000 |
| transformer | 11 of 11 | 1 | 0.091 (0.002 to 0.413) | 0.091 | 20000 |
