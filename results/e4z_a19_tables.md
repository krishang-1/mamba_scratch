| model | lr | steps | sequence accuracy | token accuracy | min loss scale | healthy |
|---|---|---|---|---|---|---|
| transformer | 0.0003 | 90000 | 0.000 | 0.351 | 256 | yes |
| transformer | 0.001 | 90000 | 0.000 | 0.278 | 1024 | yes |
| transformer | 0.003 | 90000 | 1.000 | 1.000 | 2048 | yes |
| mamba | 0.003 | 90000 | 0.985 | 0.999 | 1024 | yes |
