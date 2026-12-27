"""Regenerate every committed results table from the raw runs under results/ and compare it with the committed file.

    .venv\\Scripts\\python.exe scripts\\make_all_tables.py            (check: prints one line per file, exit 1 on any mismatch)
    .venv\\Scripts\\python.exe scripts\\make_all_tables.py --write    (rewrite the committed tables from the raw runs)

Covered (each generator is the script that made the committed file, run on the committed raw runs): e1_e2a_analysis.json, e1_e2a_tables.md, e1_e2a_rerun_analysis.json, e1_e2a_rerun_tables.md,
e3_optionA_analysis.json, e4_analysis.json, e4z_a22_analysis.json, e4z_a22_tables.md, e5_analysis.json, e5_pilot_pick.json, e5_pilot_a12_pick.json, len_eval_analysis.json, len_eval_tables.md, mqar_pilot_a13_analysis.json, mqar_pilot_a13_tables.md, c9_analysis.json, c9_tables.md, e1_long_a15_analysis.json, e1_long_a15_tables.md, e4z_a17_analysis.json, e3_allfixed_analysis.json, costs_analysis.json, e4z_a19_analysis.json, e4z_a19_tables.md, cpu_mqar_ablation_analysis.json, cpu_mqar_ablation_tables.md, and under ssd_kernel_t4/ the SSD kernel's run tables (runs 1, 2, 4) and the two
benchmark comparisons. Comparison ignores the line-ending style, and in the Job J analysis it ignores `params_all_finite`, which was computed from checkpoints that are
not committed (the regenerated value is null). NOT covered: e1_e2a_health.json (its failure flags for Job I need checkpoints that are not committed), the plots, and the raw t4_*.json job outputs
(they are data, not tables derived from other files).
"""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PY = sys.executable


def run(*args):
    subprocess.run([PY, *map(str, args)], check=True, cwd=ROOT, capture_output=True)


def regenerate(out_dir, results=RESULTS):
    """Write the regenerated tables into out_dir under the names of the committed files; returns the list of names."""
    out, s = pathlib.Path(out_dir), ROOT / "scripts"
    out.mkdir(parents=True, exist_ok=True)
    run(s / "analyze_results.py", results / "e1_e2a_runs", out / "e1_e2a_analysis.json")
    run(s / "make_tables.py", results / "e1_e2a_runs", out / "e1_e2a_tables.md", results / "e1_e2a_health.json")
    run(s / "analyze_rerun.py", results / "e1_e2a_rerun_runs", results / "e1_e2a_runs", results / "e1_e2a_health.json", out / "e1_e2a_rerun")
    (out / "e1_e2a_rerun.json").replace(out / "e1_e2a_rerun_analysis.json")
    (out / "e1_e2a_rerun.md").replace(out / "e1_e2a_rerun_tables.md")
    run(s / "analyze_e3.py", results / "e3_optionA_runs", out / "e3_optionA")
    (out / "e3_optionA.json").replace(out / "e3_optionA_analysis.json")
    run(s / "analyze_e4.py", results / "e4_runs", out / "e4")
    (out / "e4.json").replace(out / "e4_analysis.json")
    run(s / "analyze_e5.py", results / "e5_runs", out / "e5_analysis.json")
    run(s / "pick_e5_lr.py", out / "e5_pilot_pick.json", results / "e5_pilot_runs")
    run(s / "pick_e5_lr.py", out / "e5_pilot_a12_pick.json", results / "e5_pilot_runs", results / "e5_pilot_runs_a12")
    run(s / "analyze_mqar_pilot.py", results / "e4_pilot_a13_runs", out / "mqar_pilot_a13")
    (out / "mqar_pilot_a13.json").replace(out / "mqar_pilot_a13_analysis.json")
    (out / "mqar_pilot_a13.md").replace(out / "mqar_pilot_a13_tables.md")
    run(s / "analyze_c9.py", results / "c9_runs", out / "c9")
    (out / "c9.json").replace(out / "c9_analysis.json")
    (out / "c9.md").replace(out / "c9_tables.md")
    run(s / "analyze_e1_long.py", results / "e1_long_a15_runs", results / "e1_e2a_rerun_runs", out / "e1_long_a15")
    (out / "e1_long_a15.json").replace(out / "e1_long_a15_analysis.json")
    (out / "e1_long_a15.md").replace(out / "e1_long_a15_tables.md")
    run(s / "analyze_e4.py", results / "e4z_a17_runs", out / "e4z_a17", "e4z")
    (out / "e4z_a17.json").replace(out / "e4z_a17_analysis.json")
    run(s / "analyze_allfixed.py", results / "e3_allfixed_runs", out / "e3_allfixed_analysis.json")
    run(s / "analyze_costs.py", results, out / "costs_analysis.json")
    run(s / "analyze_a19.py", results / "e4z_a19_runs", results / "e4z_a19_runs" / "a19_record.json", out / "e4z_a19")
    (out / "e4z_a19.json").replace(out / "e4z_a19_analysis.json")
    (out / "e4z_a19.md").replace(out / "e4z_a19_tables.md")
    run(s / "analyze_a22.py", results / "e4z_a22_runs", results / "e4z_a22_runs" / "a22_record.json", out / "e4z_a22")
    (out / "e4z_a22.json").replace(out / "e4z_a22_analysis.json")
    (out / "e4z_a22.md").replace(out / "e4z_a22_tables.md")
    run(s / "analyze_mqar_ablation.py", results / "cpu_mqar_ablation_runs", out / "cpu_mqar_ablation")
    (out / "cpu_mqar_ablation.json").replace(out / "cpu_mqar_ablation_analysis.json")
    (out / "cpu_mqar_ablation.md").replace(out / "cpu_mqar_ablation_tables.md")
    run(s / "analyze_a23.py", results / "e4z_a23_runs", results / "e4z_a23_record.json", 11, out / "e4z_a23")   # Amendment 23 (REPORT 31)
    (out / "e4z_a23.json").replace(out / "e4z_a23_analysis.json")
    (out / "e4z_a23.md").replace(out / "e4z_a23_tables.md")
    run(s / "analyze_mqar_ablation.py", results / "cpu_mqar_ablation_runs", results / "cpu_mqar_ablation_a25_runs", out / "cpu_mqar_ablation_a25")   # Amendment 25: seeds 0 to 7
    (out / "cpu_mqar_ablation_a25.json").replace(out / "cpu_mqar_ablation_a25_analysis.json")
    (out / "cpu_mqar_ablation_a25.md").replace(out / "cpu_mqar_ablation_a25_tables.md")
    run(s / "analyze_mqar_ablation.py", results / "cpu_mqar_ablation_a25_runs", out / "cpu_mqar_ablation_a25_s2to7")   # the same over the new seeds only (25b)
    (out / "cpu_mqar_ablation_a25_s2to7.json").replace(out / "cpu_mqar_ablation_a25_s2to7_analysis.json")
    (out / "cpu_mqar_ablation_a25_s2to7.md").replace(out / "cpu_mqar_ablation_a25_s2to7_tables.md")
    run(s / "analyze_ssd_tiles.py", results / "ssd_tiles_t4", out / "ssd_tiles")                                 # Amendment 24 (REPORT 32)
    (out / "ssd_tiles.json").replace(out / "ssd_tiles_analysis.json")
    (out / "ssd_tiles.md").replace(out / "ssd_tiles_tables.md")
    t, o = results / "ssd_kernel_t4", out / "ssd_kernel_t4"                 # the SSD kernel's T4 runs (REPORT section 29)
    o.mkdir(exist_ok=True)
    for r in ("1", "2", "4"):
        run(s / "analyze_ssd_kernel.py", t / f"run{r}" / "job_ssd.json", t / f"run{r}" / "bench_ssd.json", o / f"ssd_kernel_run{r}")
    for b in ("run3_bench", "run4"):
        run(s / "compare_bench_ssd.py", t / "run2" / "bench_ssd.json", t / b / "bench_ssd.json", o / f"bench_run2_vs_{b.split('_')[0]}.md")
    run(s / "analyze_len.py", results / "t4_job_len.json", out / "len_eval")
    (out / "len_eval.json").replace(out / "len_eval_analysis.json")
    (out / "len_eval.md").replace(out / "len_eval_tables.md")
    return NAMES


NAMES = ["e4z_a22_analysis.json", "e4z_a22_tables.md", "e1_e2a_analysis.json", "e1_e2a_tables.md", "e1_e2a_rerun_analysis.json", "e1_e2a_rerun_tables.md", "e3_optionA_analysis.json", "e4_analysis.json", "e5_analysis.json", "e5_pilot_pick.json", "e5_pilot_a12_pick.json", "len_eval_analysis.json", "len_eval_tables.md", "mqar_pilot_a13_analysis.json", "mqar_pilot_a13_tables.md", "c9_analysis.json", "c9_tables.md", "e1_long_a15_analysis.json", "e1_long_a15_tables.md", "e4z_a17_analysis.json", "e3_allfixed_analysis.json", "costs_analysis.json", "e4z_a19_analysis.json", "e4z_a19_tables.md", "cpu_mqar_ablation_analysis.json", "cpu_mqar_ablation_tables.md",
         "e4z_a23_analysis.json", "e4z_a23_tables.md", "cpu_mqar_ablation_a25_analysis.json", "cpu_mqar_ablation_a25_tables.md",
         "cpu_mqar_ablation_a25_s2to7_analysis.json", "cpu_mqar_ablation_a25_s2to7_tables.md", "ssd_tiles_analysis.json", "ssd_tiles_tables.md",
         "ssd_kernel_t4/ssd_kernel_run1.json", "ssd_kernel_t4/ssd_kernel_run1.md", "ssd_kernel_t4/ssd_kernel_run2.json", "ssd_kernel_t4/ssd_kernel_run2.md",
         "ssd_kernel_t4/ssd_kernel_run4.json", "ssd_kernel_t4/ssd_kernel_run4.md", "ssd_kernel_t4/bench_run2_vs_run3.md", "ssd_kernel_t4/bench_run2_vs_run4.md"]


def _mask(x):
    if isinstance(x, dict):
        return {k: (None if k == "params_all_finite" else _mask(v)) for k, v in x.items()}
    return [_mask(v) for v in x] if isinstance(x, list) else x


def normalised(path):
    text = pathlib.Path(path).read_bytes().decode("utf-8").replace("\r\n", "\n")
    return _mask(json.loads(text)) if str(path).endswith(".json") else text


def mismatches(out_dir, committed=RESULTS):
    return [n for n in NAMES if normalised(pathlib.Path(out_dir) / n) != normalised(pathlib.Path(committed) / n)]


def main(write):
    tmp = ROOT / "runs" / "regen_tables"
    regenerate(tmp)
    bad = mismatches(tmp)
    for n in NAMES:
        print(("MISMATCH " if n in bad else "same     ") + n)
    if write:
        for n in bad:
            data = (tmp / n).read_bytes()
            old = (RESULTS / n).read_bytes()
            (RESULTS / n).write_bytes(data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n") if b"\r\n" in old else data)
        print("rewrote", bad)
        return 0
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main("--write" in sys.argv))
