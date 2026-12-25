"""scripts/analyze_ssd_kernel.py on synthetic job records (CPU only)."""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import analyze_ssd_kernel as a  # noqa: E402

ENV = {"gpus": ["Tesla T4", "Tesla T4"], "capability": [7, 5], "torch": "2.x", "cuda": "12.x", "triton": "3.x", "python": "3.11", "nproc": 4}


def case(name, outcome="passed", msg=""):
    return {"test": f"tests.test_ssd_kernel::{name}", "seconds": 1.0, "outcome": outcome, "message": msg}


def make_tests(cases, rc=0):
    return {"returncode": rc, "seconds": 100.0, "summary": "", "cases": cases,
            "counts": {k: sum(c["outcome"] == k for c in cases) for k in ("passed", "failure", "error", "skipped")}}


def job(cases, mutants, baseline=True):
    return {"commit": "abc", "dirty": False, "environment": ENV, "session_seconds": 1.0, "tests": make_tests(cases, 0 if baseline else 1),
            "baseline_passed": baseline, "mutants": mutants, "mutant_summary": {"total": len(mutants)}}


def bench(rows):
    return {"meta": {"chunk": 64, "repeats": 20, "warmup": 3}, "rows": rows}


def row(backend, ps, n, l, ms, oom=False):
    r = {"backend": backend, "pass": ps, "b": 2, "l": l, "h": 8, "p": 64, "d": 512, "n": n}
    r.update({"oom": True} if oom else {"median_ms": ms, "min_ms": ms * 0.9, "max_ms": ms * 1.1, "repeats": 20, "peak_extra_MiB": 10.0})
    return r


MUT = [{"name": "m1", "result": "caught"}, {"name": "m2", "result": "SURVIVED"}, {"name": "m3", "result": "caught (timeout)"},
       {"name": "m4", "result": "not run (time limit)"}]


def test_counts_and_failures():
    r = a.analyze(job([case("t1"), case("t2", "failure", "assert 2e-4 <= 1e-4"), case("t3", "skipped")], MUT, baseline=False), None)
    assert (r["tests"]["total"], r["tests"]["passed"], r["tests"]["failure"], r["tests"]["skipped"]) == (3, 1, 1, 1)
    assert r["tests"]["not_passed"] == [{"test": "tests.test_ssd_kernel::t2", "outcome": "failure", "message": "assert 2e-4 <= 1e-4"}]
    m = r["mutants"]
    assert (m["caught"], m["survived"], m["not_run"], m["timeouts"], m["total"]) == (2, ["m2"], ["m4"], ["m3"], 4)
    assert m["meaningful"] is False                                 # the unchanged code failed a test


def test_mutants_meaningful_only_with_passing_baseline_and_all_patterns():
    assert a.analyze(job([case("t1")], MUT), None)["mutants"]["meaningful"] is True
    bad = MUT + [{"name": "m5", "result": "bad pattern"}]
    assert a.analyze(job([case("t1")], bad), None)["mutants"]["meaningful"] is False


def test_bench_table_speedup_and_oom():
    rows = [row("ssd_torch", "fwd", 16, 256, 2.0), row("ssd_kernel", "fwd", 16, 256, 0.5), row("mamba1_kernel", "fwd", 16, 256, 1.0),
            row("ssd_torch", "fwd+bwd", 16, 256, 6.0), row("ssd_kernel", "fwd+bwd", 16, 256, 3.0, oom=True), row("mamba1_kernel", "fwd+bwd", 16, 256, 2.0),
            row("ssd_torch", "fwd", 16, 1024, 8.0), row("ssd_kernel", "fwd", 16, 1024, 1.0)]
    t = a.bench_table(bench(rows))
    assert [(r["pass"], r["l"]) for r in t] == [("fwd", 256), ("fwd", 1024), ("fwd+bwd", 256)]
    assert t[0]["kernel_speedup_vs_torch"] == 4.0 and t[1]["kernel_speedup_vs_torch"] == 8.0
    assert t[1]["mamba1_kernel"] is None and t[1]["mamba1_kernel_note"] == "missing"
    assert t[2]["ssd_kernel"] is None and t[2]["ssd_kernel_note"] == "oom" and t[2]["kernel_speedup_vs_torch"] is None


def test_main_writes_both_files_and_lists_reruns(tmp_path):
    j, b, rr = tmp_path / "job.json", tmp_path / "bench.json", tmp_path / "rerun.json"
    j.write_text(json.dumps(job([case("t1"), case("t2", "failure", "x")], MUT, baseline=False)))
    b.write_text(json.dumps(bench([row("ssd_torch", "fwd", 16, 256, 2.0), row("ssd_kernel", "fwd", 16, 256, 0.5), row("mamba1_kernel", "fwd", 16, 256, 1.0)])))
    rr.write_text(json.dumps({"tests": make_tests([case("t2")])}))
    out = a.main(str(j), str(b), str(tmp_path / "out"), str(rr))
    md = (tmp_path / "out.md").read_text()
    assert out["reruns"][0]["passed"] == 1 and "| rerun 1 | 1 | 1 | 0 |" in md and "Count not meaningful" in md and "| fwd | 16 | 256 | 2.000 | 0.500 | 1.000 | 4.00 |" in md
    assert json.loads((tmp_path / "out.json").read_text())["tests"]["failure"] == 1
    out = a.main(str(j), str(tmp_path / "no_bench.json"), str(tmp_path / "nb"))    # benchmark missing: tables still written
    assert out["bench"] == [] and (tmp_path / "nb.md").exists()


def test_bug_stopped_at_the_unchanged_codes_failure_is_undetermined():
    muts = [{"name": "a", "result": "caught", "first_failure": "w/tests/test_ssd_kernel.py:71: AssertionError: A: inf"},
            {"name": "b", "result": "caught", "first_failure": "w/tests/test_ssd_kernel.py:64: AssertionError: y 1.74e-01"}]
    r = a.analyze(job([case("t1"), case("t2", "failure", "AssertionError: A: inf\nassert inf < 0.0001")], muts, baseline=False), None)
    assert r["mutants"]["undetermined"] == ["a"] and r["mutants"]["caught_by_passing_tests"] == 1
    assert a.analyze(job([case("t1")], muts), None)["mutants"]["undetermined"] == []      # nothing failed: nothing undetermined


def test_compare_two_benchmark_runs(tmp_path):
    import compare_bench_ssd as c
    a = bench([row("ssd_torch", "fwd", 16, 256, 2.0), row("ssd_kernel", "fwd", 16, 256, 0.5), row("ssd_kernel", "fwd+bwd", 16, 256, 1.0, oom=True)])
    b = bench([row("ssd_torch", "fwd", 16, 256, 3.0), row("ssd_kernel", "fwd", 16, 256, 0.5)])
    rows, speed = c.compare(a, b)
    assert [(r["backend"], r["ratio_b_over_a"]) for r in rows] == [("ssd_kernel", 1.0), ("ssd_torch", 1.5)]
    assert speed == {("fwd", 16, 256): (4.0, 6.0)}
    (tmp_path / "a.json").write_text(json.dumps(a)); (tmp_path / "b.json").write_text(json.dumps(b))
    c.main(str(tmp_path / "a.json"), str(tmp_path / "b.json"), str(tmp_path / "o.md"))
    assert "| fwd | 16 | 256 | 4.00 | 6.00 |" in (tmp_path / "o.md").read_text()
