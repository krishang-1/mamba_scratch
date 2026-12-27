"""kaggle/job_suite.py: test counts (bug B26: the count line is missing at -qq, and need not be the last line)."""
import importlib.util
import pathlib

spec = importlib.util.spec_from_file_location("job_suite", pathlib.Path(__file__).resolve().parent.parent / "kaggle" / "job_suite.py")
js = importlib.util.module_from_spec(spec)
spec.loader.exec_module(js)                                 # main() only runs as a script

XML = """<?xml version="1.0" encoding="utf-8"?><testsuites name="pytest tests"><testsuite name="pytest" errors="1" failures="2" skipped="192"
tests="715" time="560.1"></testsuite></testsuites>"""

QQ = """........................................................................ [ 10%]
...........................ssssssssssssssssssssssssssssssssssssss....... [ 50%]
=============================== warnings summary ===============================
tests/test_analysis.py::test_plots_are_written
  PyparsingDeprecationWarning: 'enablePackrat' deprecated

-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
"""                                                         # the shape of job suite's output at -qq (2026-12-25): no count line


def test_counts_come_from_the_xml_when_there_is_no_count_line():
    c = js.counts(QQ, XML)
    assert (c["passed"], c["failed"], c["error"], c["skipped"]) == (520, 2, 1, 192)
    assert c["summary_line_found"] is False and c["summary_agrees"] is None


def test_the_count_line_is_found_when_it_is_not_the_last_line():
    out = "....s [100%]\n=== short test summary info ===\n2 failed, 520 passed, 192 skipped, 1 error, 52 warnings in 560.12s\n\nextra line after it\n"
    assert js.summary_counts(out) == {"failed": 2, "passed": 520, "skipped": 192, "error": 1, "warning": 52}
    c = js.counts(out, XML)
    assert c["summary_line_found"] and c["summary_agrees"]


def test_a_count_line_that_disagrees_with_the_xml_is_flagged():
    c = js.counts("519 passed, 192 skipped in 3.00s\n", XML)
    assert c["summary_agrees"] is False and c["passed"] == 520


def test_a_single_xml_testsuite_root_is_read():
    x = '<testsuite name="pytest" errors="0" failures="0" skipped="3" tests="10" time="1.0"></testsuite>'
    assert js.junit_counts(x) == {"passed": 7, "failed": 0, "error": 0, "skipped": 3}
