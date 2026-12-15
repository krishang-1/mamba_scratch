# Length evaluation of Job M checkpoints (exploratory, Amendment 11; cannot settle C3, C4, C5)


## L = 256

| variant | seq acc seeds 0, 1, 2 | mean | difference to default (95% interval) |
|---|---|---|---|
| allfixed | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| default | 1.000, 1.000, 1.000 | 1.000 | - |
| n1 | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| n4 | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| narrow | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| noB | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| noC | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| noconv | 0.930, 0.487, 0.916 | 0.778 | -0.222 +- 0.625: not resolved (interval includes 0) |
| nodelta | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |
| zoh | 1.000, 1.000, 1.000 | 1.000 | +0.000 +- 0.000: not resolved (interval includes 0) |

## L = 1024

| variant | seq acc seeds 0, 1, 2 | mean | difference to default (95% interval) |
|---|---|---|---|
| allfixed | 0.314, 0.415, 0.166 | 0.299 | -0.701 +- 0.312: first is smaller |
| default | 0.998, 1.000, 1.000 | 0.999 | - |
| n1 | 0.968, 1.000, 1.000 | 0.989 | -0.010 +- 0.043: not resolved (interval includes 0) |
| n4 | 1.000, 1.000, 0.997 | 0.999 | -0.000 +- 0.006: not resolved (interval includes 0) |
| narrow | 1.000, 1.000, 1.000 | 1.000 | +0.001 +- 0.003: not resolved (interval includes 0) |
| noB | 1.000, 1.000, 1.000 | 1.000 | +0.001 +- 0.003: not resolved (interval includes 0) |
| noC | 1.000, 1.000, 1.000 | 1.000 | +0.001 +- 0.003: not resolved (interval includes 0) |
| noconv | 0.941, 0.472, 0.928 | 0.780 | -0.219 +- 0.666: not resolved (interval includes 0) |
| nodelta | 0.893, 0.971, 0.345 | 0.736 | -0.263 +- 0.849: not resolved (interval includes 0) |
| zoh | 1.000, 1.000, 1.000 | 1.000 | +0.001 +- 0.003: not resolved (interval includes 0) |

## L = 4096

| variant | seq acc seeds 0, 1, 2 | mean | difference to default (95% interval) |
|---|---|---|---|
| allfixed | 0.129, 0.146, 0.088 | 0.121 | -0.763 +- 0.507: first is smaller |
| default | 0.658, 1.000, 0.994 | 0.884 | - |
| n1 | 0.229, 0.847, 1.000 | 0.692 | -0.192 +- 0.546: not resolved (interval includes 0) |
| n4 | 1.000, 1.000, 0.412 | 0.804 | -0.080 +- 1.160: not resolved (interval includes 0) |
| narrow | 0.518, 0.892, 0.495 | 0.635 | -0.249 +- 0.539: not resolved (interval includes 0) |
| noB | 1.000, 1.000, 1.000 | 1.000 | +0.116 +- 0.486: not resolved (interval includes 0) |
| noC | 0.886, 1.000, 1.000 | 0.962 | +0.078 +- 0.322: not resolved (interval includes 0) |
| noconv | 0.932, 0.454, 0.519 | 0.635 | -0.249 +- 1.128: not resolved (interval includes 0) |
| nodelta | 0.268, 0.332, 0.131 | 0.243 | -0.641 +- 0.590: first is smaller |
| zoh | 0.914, 0.972, 1.000 | 0.962 | +0.078 +- 0.385: not resolved (interval includes 0) |

## L = 16384

| variant | seq acc seeds 0, 1, 2 | mean | difference to default (95% interval) |
|---|---|---|---|
| allfixed | 0.080, 0.086, 0.070 | 0.079 | -0.471 +- 0.821: not resolved (interval includes 0) |
| default | 0.249, 0.910, 0.490 | 0.550 | - |
| n1 | 0.079, 0.429, 0.818 | 0.442 | -0.107 +- 1.014: not resolved (interval includes 0) |
| n4 | 0.977, 0.855, 0.150 | 0.661 | +0.111 +- 1.374: not resolved (interval includes 0) |
| narrow | 0.167, 0.406, 0.198 | 0.257 | -0.293 +- 0.524: not resolved (interval includes 0) |
| noB | 1.000, 0.845, 0.798 | 0.881 | +0.331 +- 1.014: not resolved (interval includes 0) |
| noC | 0.280, 1.000, 1.000 | 0.760 | +0.210 +- 0.649: not resolved (interval includes 0) |
| noconv | 0.906, 0.445, 0.203 | 0.518 | -0.031 +- 1.497: not resolved (interval includes 0) |
| nodelta | 0.095, 0.151, 0.084 | 0.110 | -0.439 +- 0.755: not resolved (interval includes 0) |
| zoh | 0.493, 0.500, 0.816 | 0.603 | +0.054 +- 1.002: not resolved (interval includes 0) |
