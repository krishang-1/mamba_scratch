# Kaggle jobs

Every GPU job is one private Kaggle kernel (script type, internet off) built by `kaggle\build_job.py`: the packages `mamba\`, `tests\`, `scripts\` and the entry script are embedded as one base64 zip in
`kaggle\jobs\<job>\script.py` (that folder is git-ignored and rebuilt each time). Commands below are for `cmd.exe`, run from the repository root. They use the Kaggle CLI with credentials that are
already configured; this repository never stores or prints a token. If a push is refused with "Permission denied" the login has expired: run `.venv\Scripts\kaggle.exe auth login --force` yourself.

Per job: **build**, **push** (`-t` is the kernel timeout in seconds; the accelerator is one machine with 2 x Tesla T4), **status**, **output**. Kaggle allows 2 GPU sessions at a time.

    .venv\Scripts\python.exe kaggle\build_job.py JOB
    .venv\Scripts\kaggle.exe kernels push -p kaggle\jobs\JOB --accelerator NvidiaTeslaT4 -t SECONDS
    .venv\Scripts\kaggle.exe kernels status krishangraju/mamba-scratch-job-JOB
    .venv\Scripts\kaggle.exe kernels output krishangraju/mamba-scratch-job-JOB -p runs\kaggle_JOB

To download only the small result files (no checkpoints; use this on a machine short of memory): add `--file-pattern ".*\.(json|jsonl|log)$"` to the `output` command.
Jobs that train need the amendment named in the table to be committed first; the job file has an `..._APPROVED = True` line (or a `LR` setting) that is set by hand only after that.
Costs are GPU seconds by script timers (sum over runs); Kaggle's own quota counts session wall-clock.

**Kernel launch setting (`scan=kernel`) per job.** Every job up to and including `q`, so every result before Amendment 16, ran with the kernel's original rule: 16 channels per program (BD) and 1 warp at d_state <= 16 (2 or 4 warps only at larger states, which no experiment used; every saved run has d_state 1, 4 or 16). Job `p` set the setting through `MAMBA_KERNEL_BD` and `MAMBA_KERNEL_WARPS16`: each sweep point its own, and both test sessions BD 64 with 4 warps. Jobs after `p` (from `r` on) use the new default, BD 64 with 4 warps at d_state 16 (REPORT.md section 25). To reproduce a result from before Amendment 16 with the same launch setting, set both variables in the job's environment: `MAMBA_KERNEL_BD=16` and `MAMBA_KERNEL_WARPS16=1` (identical to the old rule at d_state <= 16). Outputs of the two settings differed by at most 2e-7 relative in the sweep, so results should agree to rounding, but that is measured for the scan alone, not for training.

| job | what it does | amendment | push `-t` | measured cost |
|---|---|---|---|---|
| `a` | environment check (GPU, torch, Triton) | PLAN.md | 1200 | not tabulated here; see PROJECT_LOG.md |
| `b` | kernel correctness tests and scan benchmark | PLAN.md | 1800 | not tabulated here; see REPORT.md section 3 |
| `c` | planted bugs in the Triton kernel, GPU kernel tests against each | PLAN.md | 2400 | not tabulated here; see REPORT.md section 3 |
| `d`, `e` | training-step throughput, generation timing (REPORT 5) | PLAN.md | 1800, 1200 | not tabulated here; see REPORT.md section 5 |
| `f` | learnability check at 10% of the steps | EXPERIMENTS.md | 2400 | not tabulated here; see PROJECT_LOG.md |
| `g`, `h` | Amendment 2 runs and the 2b fallback | 2, 2b | 3300, 2100 | not tabulated here; see REPORT.md section 6 |
| `i` | E1 and E2a, 18 runs (the 9 Mamba runs were superseded by `j`) | 3 | 16200 | 3.70 GPU-h |
| `b14`, `b14b` | instrumented re-run and validation of the B14 fix (REPORT 8) | 4 | 2100, 1500 | budget 0.5 GPU-h for the pair (REPORT.md section 8) |
| `j` | the 9 Mamba runs repeated with the B14 fix | 4 | 9000 | 2.25 GPU-h |
| `e5p` | E5 learning-rate pilot, 3e-4 / 1e-3 / 3e-3 (6 runs, 610 steps) | 5 | 1800 | 893 s |
| `e5q` | pilot extension to 1e-2 and 3e-2 (`LRS_DEFAULT` prefix); needs the private dataset `krishangraju/tinystories-bpe4096-100m` | 8 | 1800 | 407 s |
| `k` | E4, 24 runs over three launches; the budget rule and reused runs are in the file | 6, 6b, 6c | 14400 | 14,163.8 s in total |
| `l` | E3 all-fixed arm on Selective Copying (`PART = "arm"`) | 7 | 5400 | 3,274.1 s |
| `m` | E3 option A, induction-heads ablation grid, 30 runs (`PART = "grid"`) | 7 | 16200 | 11,102.9 s |
| `e5` | full E5: Mamba (lr 1e-2) and transformer (lr 3e-3), 3 seeds each, two lanes | 9, 10 | 7200 | not in this table: see the report of the run |
| `len` | exploratory length evaluation of job `m`'s checkpoints (needs job `m`'s output as a kernel source, set by `build_job.py`) | 9, 11 | 2700 | not in this table: see the report of the run |
| `r` | E4 in the Zoology query format, 4 and 16 pairs, both models, 3 seeds (`PART = "zmqar"`) | 17 | 7200 | 7,320.1 s (10 of 12 runs; REPORT section 26) |
| `s` | the two runs job `r` skipped (4 pairs, seed 2, Mamba then transformer, in series on one GPU; budget rule of Amendment 18; `PART = "zmqar2"`) | 18 | 3600 | 1,212.0 s (REPORT section 26) |
| `a19` | Amendment 19 pilot: MQAR 16 pairs, Zoology format, transformer at three rates, then one Mamba run only if one rate learns; two lanes, wall-clock cap 8,700 s (`scripts/run_a19.py`) | 19, 21a | 9000 | 6,182 s of session (about 1.72 h of quota); 8,194.3 GPU-s |
| `a22` | Amendment 22: C6 in the Zoology format, lr 3e-3, 90,000 steps, seeds 1 to 3; 16 pairs, then 64 pairs only if the budget allows (probe first); Mamba on GPU 0 and the transformer on GPU 1 together; wall-clock cap 9,000 s (`scripts/run_a22.py`) | 22 | 9300 | not run yet |
| `abl0`, `abl1` | Amendment 20 format ablation, seed 0 / seed 1, CPU only: push **without** `--accelerator` | 20, 21b | 43200 | not run yet (no GPU) |
| `ssd` | Mamba-2 SSD Triton kernel: tests/test_ssd_kernel.py on GPU 0, the 35 planted bugs of scripts/ssd_kernel_mutants.py on GPU 1 (GPU 0 joins), then scripts/bench_ssd.py alone (`kaggle/job_ssd.py`) | user's approval 2026-12-25 (1.5 GPU-h) | 5400 | not run yet |
| `ssd2` | rerun of named SSD kernel tests only (`PART = "rerun"`; set `SELECT` in `build_job.py`'s PREFIX) | as `ssd`, at most 2 reruns | 1800 | not run yet |

Analysis after download (all read `runs\kaggle_JOB`; see each script's docstring): `scripts\analyze_rerun.py` (E1, E2a), `scripts\analyze_e3.py` (option A), `scripts\analyze_e4.py` (E4), `scripts\pick_e5_lr.py` (E5 pilot rule),
`scripts\run_health.py` (health rule). `scripts\make_all_tables.py` checks that every committed table matches a regeneration from the committed raw runs.

Dry runs on the laptop (no GPU): `job_k.py` with `JOB_K_DRYRUN=fake`, `job_e3.py` and `job_e5.py` with `E5_DRYRUN=fake` / `cpu`, `job_len.py` with `LEN_DEVICE=cpu LEN_SCAN=fast` (see each file's docstring).
