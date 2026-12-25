"""Tables for the SSD kernel's Kaggle job (job ssd, and reruns from job ssd2): environment, tests, planted bugs, benchmark.

    .venv\\Scripts\\python.exe scripts\\analyze_ssd_kernel.py JOB_JSON BENCH_JSON OUT_PREFIX [RERUN_JSON ...]

Writes OUT_PREFIX.json and OUT_PREFIX.md. Reads only what the job wrote: job_ssd.json (tests per case, planted bugs) and bench_ssd.json (rows).
The planted-bug count is given only if the unchanged code passed every test on GPU 0; otherwise the table says the count is not meaningful.
A rerun (PART "rerun") is listed beside the first run, never merged into it.
"""
import json
import pathlib
import sys

BACKENDS = ("ssd_torch", "ssd_kernel", "mamba1_kernel")


def tests_summary(t):
    bad = [c for c in t["cases"] if c["outcome"] in ("failure", "error")]
    return {"total": len(t["cases"]), **t["counts"], "returncode": t["returncode"], "seconds": t["seconds"],
            "not_passed": [{"test": c["test"], "outcome": c["outcome"], "message": c["message"]} for c in bad]}


def baseline_messages(job):
    """First line of each failure message of the unchanged code's run, e.g. "AssertionError: A: inf"."""
    out = []
    for c in job["tests"]["cases"]:
        if c["outcome"] in ("failure", "error") and c["message"]:
            first = c["message"].splitlines()[0].strip()
            out.append(first)
    return out


def mutants_summary(job):
    """Caught bugs whose first failure (pytest -x) is the same assertion as a failure of the unchanged code are 'undetermined': the run stopped at a
    test that fails anyway, so whether a later test would catch the bug is unknown. The match is on the failure's message line."""
    ms = job.get("mutants", [])
    base = baseline_messages(job)
    undetermined = [m["name"] for m in ms if m["result"] == "caught" and base and any(m.get("first_failure", "").endswith(b) for b in base)]
    out = {"baseline_passed": job.get("baseline_passed"), "total": job.get("mutant_summary", {}).get("total", len(ms)),
           "caught": sum(m["result"].startswith("caught") for m in ms), "survived": [m["name"] for m in ms if m["result"] == "SURVIVED"],
           "not_run": [m["name"] for m in ms if m["result"].startswith("not run")], "bad_pattern": [m["name"] for m in ms if m["result"] == "bad pattern"],
           "timeouts": [m["name"] for m in ms if m["result"] == "caught (timeout)"], "undetermined": undetermined}
    out["caught_by_passing_tests"] = out["caught"] - len(undetermined)
    out["meaningful"] = bool(out["baseline_passed"]) and not out["bad_pattern"]
    return out


def bench_table(bench):
    """One row per (n, l, pass): the median ms of each backend, the kernel's speed-up over ssd_torch, and peak extra memory."""
    cell = {}
    for r in bench["rows"]:
        cell[(r["n"], r["l"], r["pass"], r["backend"])] = r
    rows = []
    for n, l, ps in sorted({(r["n"], r["l"], r["pass"]) for r in bench["rows"]}, key=lambda k: (k[2] != "fwd", k[0], k[1])):
        row = {"n": n, "l": l, "pass": ps}
        for b in BACKENDS:
            r = cell.get((n, l, ps, b), {"missing": True})
            row[b] = None if r.get("oom") or r.get("missing") else {k: r[k] for k in ("median_ms", "min_ms", "max_ms", "peak_extra_MiB")}
            row[b + "_note"] = "oom" if r.get("oom") else ("missing" if r.get("missing") else "")
        t, k = row["ssd_torch"], row["ssd_kernel"]
        row["kernel_speedup_vs_torch"] = t["median_ms"] / k["median_ms"] if t and k else None
        rows.append(row)
    return rows


def fmt(v, nd=3):
    return "-" if v is None else f"{v:.{nd}f}"


def markdown(a):
    e = a["environment"]
    t, m = a["tests"], a["mutants"]
    lines = [f"# SSD kernel on Kaggle (job ssd, commit {a['commit']})", "",
             f"GPU: {', '.join(e['gpus'])} (sm_{e['capability'][0]}{e['capability'][1]}); torch {e['torch']}, CUDA {e['cuda']}, Triton {e['triton']}, Python {e['python']}; "
             f"{e['nproc']} CPUs. One session, one machine.", "",
             "## Tests (tests/test_ssd_kernel.py, tolerances as committed)", "",
             "| run | total | passed | failed | errors | skipped | seconds |", "|---|---|---|---|---|---|---|",
             f"| first | {t['total']} | {t['passed']} | {t['failure']} | {t['error']} | {t['skipped']} | {t['seconds']:.0f} |"]
    for i, r in enumerate(a["reruns"], 1):
        lines.append(f"| rerun {i} | {r['total']} | {r['passed']} | {r['failure']} | {r['error']} | {r['skipped']} | {r['seconds']:.0f} |")
    for r in [t, *a["reruns"]]:
        for c in r["not_passed"]:
            lines.append(f"\n- not passed: `{c['test']}` ({c['outcome']}): {c['message'][:300]}")
    lines += ["", "## Planted bugs (scripts/ssd_kernel_mutants.py, one at a time in a scratch copy, pytest -x on the test file)", ""]
    if not m["meaningful"]:
        lines.append(f"**Count not meaningful:** the unchanged code {'did not pass every test' if not m['baseline_passed'] else 'passed'}"
                     f"{'; patterns that did not match: ' + ', '.join(m['bad_pattern']) if m['bad_pattern'] else ''}.")
    lines.append(f"Caught {m['caught']} of {m['total']}; survived {len(m['survived'])}; not run {len(m['not_run'])}; caught by timeout {len(m['timeouts'])}.")
    if m["undetermined"]:
        lines.append(f"Of the caught, {len(m['undetermined'])} stopped at the same failure as the unchanged code (undetermined); "
                     f"**caught by a test the unchanged code passes: {m['caught_by_passing_tests']} of {m['total']}**.")
    for k in ("survived", "not_run", "timeouts", "undetermined"):
        if m[k]:
            lines.append(f"- {k.replace('_', ' ')}: " + "; ".join(m[k]))
    meta = a["bench_meta"]
    lines += ["", f"## Benchmark (fp32, b {a['bench_shape']['b']}, h {a['bench_shape']['h']}, p {a['bench_shape']['p']}, d = h p = {a['bench_shape']['d']}, chunk {meta['chunk']}; "
              f"median of {meta['repeats']} after {meta['warmup']} warm-ups, ms)", "",
              "SSD and Mamba-1 are different layers at equal state size (b x d x n), not equivalent computations.", "",
              "| pass | n | L | ssd_torch | ssd_kernel | mamba1_kernel | torch / kernel | peak extra MiB (torch, kernel, mamba1) |", "|---|---|---|---|---|---|---|---|"]
    for r in a["bench"]:
        def ms(b):
            return fmt(r[b]["median_ms"]) if r[b] else r[b + "_note"]

        def mem(b):
            return fmt(r[b]["peak_extra_MiB"], 1) if r[b] else r[b + "_note"]
        lines.append(f"| {r['pass']} | {r['n']} | {r['l']} | {ms('ssd_torch')} | {ms('ssd_kernel')} | {ms('mamba1_kernel')} | {fmt(r['kernel_speedup_vs_torch'], 2)} | "
                     f"{mem('ssd_torch')}, {mem('ssd_kernel')}, {mem('mamba1_kernel')} |")
    return "\n".join(lines) + "\n"


def analyze(job, bench, reruns=()):
    shape = {k: bench["rows"][0][k] for k in ("b", "h", "p", "d")} if bench and bench.get("rows") else None
    return {"commit": job.get("commit"), "dirty": job.get("dirty"), "environment": job["environment"], "session_seconds": job.get("session_seconds"),
            "tests": tests_summary(job["tests"]), "reruns": [tests_summary(r["tests"]) for r in reruns], "mutants": mutants_summary(job),
            "bench_meta": bench["meta"] if bench else None, "bench_shape": shape, "bench": bench_table(bench) if bench else []}


def main(job_path, bench_path, prefix, *rerun_paths):
    job = json.loads(pathlib.Path(job_path).read_text())
    bp = pathlib.Path(bench_path)
    bench = json.loads(bp.read_text()) if bp.exists() else None
    a = analyze(job, bench, [json.loads(pathlib.Path(p).read_text()) for p in rerun_paths])
    pathlib.Path(prefix + ".json").write_text(json.dumps(a, indent=1))
    pathlib.Path(prefix + ".md").write_text(markdown(a) if bench else markdown({**a, "bench_meta": {"chunk": "-", "repeats": "-", "warmup": "-"},
                                                                                  "bench_shape": {"b": "-", "h": "-", "p": "-", "d": "-"}}))
    return a


if __name__ == "__main__":
    main(*sys.argv[1:])
