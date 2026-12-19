"""Percentages quoted in README.md and REPORT.md about cost, each recomputed from the committed raw file it comes from.

kernel_a16: scan forward + backward on one T4, old launch rule against the new default 64x4 (REPORT section 25): speedup = 1 - new / old, median times.
b14_fix: Mamba training step with the B14 fix against without (REPORT section 8.4): slowdown = best fixed / best old - 1.
job_k_cap: Job K's GPU seconds over its 3.9 GPU-h cap (REPORT section 11).
c9_nodelta_params: parameters of the no-delta model against the default (REPORT section 23).

    .venv\\Scripts\\python.exe scripts\\analyze_costs.py results results\\costs_analysis.json
"""
import json
import pathlib
import sys


def main(results, out):
    R = pathlib.Path(results)
    load = lambda p: json.loads((R / p).read_text())
    sweep = load("t4_job_p_sweep.json")["configs"]
    kernel = {shape: {"old_s": sweep["default"][shape], "new_s": sweep["64x4"][shape], "speedup_percent": 100 * (1 - sweep["64x4"][shape] / sweep["default"][shape])} for shape in ("E1", "E5")}
    bench = load("b14/bench.json")
    b14 = {k: {"old_ms": min(v["old_ms_per_step"]), "fixed_ms": min(v["fixed_ms_per_step"]), "slowdown_percent": 100 * (min(v["fixed_ms_per_step"]) / min(v["old_ms_per_step"]) - 1)} for k, v in bench.items()}
    k_s = sum(load(f)["gpu_seconds_total"] for f in ("t4_job_k_launch1.json", "t4_job_k_launch2.json", "t4_job_k_relaunch3.json"))
    cap = 3.9 * 3600
    params = {v: load(f"c9_runs/e3ih_mamba_{v}_lr0.001_s3/summary.json")["params"] for v in ("default", "nodelta")}
    r = {"kernel_a16": kernel, "b14_fix": b14,
         "job_k_cap": {"gpu_seconds": k_s, "cap_s": cap, "over_percent": 100 * (k_s / cap - 1)},
         "c9_nodelta_params": {**params, "fewer_percent": 100 * (1 - params["nodelta"] / params["default"])}}
    pathlib.Path(out).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
