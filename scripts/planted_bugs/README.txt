Planted-bug scripts: each plants one bug at a time in a scratch copy of the repo and runs the tests that should catch it.
    .venv\Scripts\python.exe scripts\planted_bugs\plant_scan.py . C:\full\path\to\.venv\Scripts\python.exe
plant_scan.py    fast scan (mamba/ssm_scan.py)      plant_lanes.py  CPU lane spec (mamba/ssm_lanes.py)
plant_ssd.py     SSD reference                      plant_stage4.py baseline, data, train, eval, ablations, stats
The kernel's bugs are kaggle/kernel_mutants.py, run on a GPU by kaggle/job_c.py (results/t4_job_c_kernel_mutants.json).
Mutants listed under EQUIVALENT in these files were discarded because they change nothing observable; the lists are the audit trail.
