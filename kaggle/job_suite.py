"""Job suite: in a CPU-only Kaggle session with internet, clone main at HEAD from GitHub (a fresh clone, not the embedded payload), record
its commit, install the test requirements as CI does (tokenizers 0.23.3), run the full CPU test suite (slow tests included) and
make_all_tables.py and check_readme_numbers.py, and record the counts.

Counts come from pytest's JUnit XML report, which does not depend on the verbosity. Bug B26: the first version passed -q on top of the
project's addopts (-q), and at -qq pytest prints no count line, so a parser of the last output line found nothing. The count line, where
it is printed, is now searched in every output line and must agree with the XML.

Results: /kaggle/working/job_suite.json and /kaggle/working/job_suite.log.
"""
import json, os, platform, re, subprocess, sys, time
import xml.etree.ElementTree as ET

KINDS = ("passed", "failed", "skipped", "deselected", "xfailed", "xpassed", "error", "errors", "warning", "warnings")


def summary_counts(stdout):
    """Counts from pytest's last count line ("520 passed, 192 skipped, 52 warnings in 560.12s"), wherever it is; {} if there is none."""
    lines = [l for l in stdout.splitlines() if re.search(r"\b\d+ (passed|failed|error|errors|skipped|deselected)\b", l) and re.search(r" in [\d.]+s", l)]
    if not lines:
        return {}
    c = {k: int(v) for v, k in re.findall(r"(\d+) (" + "|".join(KINDS) + r")\b", lines[-1])}
    for a, b in (("errors", "error"), ("warnings", "warning")):
        if a in c:
            c[b] = c.pop(a)
    return c


def junit_counts(xml_text):
    """passed, failed, error, skipped summed over the report's test suites."""
    root = ET.fromstring(xml_text)
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    n = {k: sum(int(s.get(k, 0)) for s in suites) for k in ("tests", "failures", "errors", "skipped")}
    return {"passed": n["tests"] - n["failures"] - n["errors"] - n["skipped"], "failed": n["failures"], "error": n["errors"], "skipped": n["skipped"]}


def counts(stdout, xml_text):
    """The XML's counts, and whether pytest's count line (if printed) agrees with them."""
    j, s = junit_counts(xml_text), summary_counts(stdout)
    agree = None if not s else all(s.get(k, 0) == j[k] for k in ("passed", "failed", "error", "skipped"))
    return {**j, "summary_line_found": bool(s), "summary_agrees": agree}


def main():
    t0 = time.time()
    work = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
    clone = os.path.join(work, "clone")
    log = open(os.path.join(work, "job_suite.log"), "w")
    R = {"payload_commit": globals().get("COMMIT"), "python": platform.python_version(), "cpu_count": os.cpu_count()}

    def sh(cmd, cwd=None):
        t = time.time()
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
        log.write(f"$ {' '.join(cmd)}\n{p.stdout[-20000:]}\n{p.stderr[-5000:]}\nreturncode {p.returncode} ({time.time() - t:.1f} s)\n\n")
        log.flush()
        return p

    def save():
        R["session_seconds"] = round(time.time() - t0, 1)
        open(os.path.join(work, "job_suite.json"), "w").write(json.dumps(R, indent=1))

    R["clone_rc"] = sh(["git", "clone", "--depth", "1", "https://github.com/krishang-1/mamba_scratch.git", clone]).returncode
    R["head"] = sh(["git", "rev-parse", "HEAD"], cwd=clone).stdout.strip()
    R["pip_rc"] = sh([sys.executable, "-m", "pip", "install", "-q", "numpy>=1.26", "pytest>=8.0", "matplotlib", "tokenizers==0.23.3"]).returncode
    import torch
    R["torch"] = torch.__version__
    save()
    xml = os.path.join(work, "pytest_junit.xml")
    p = sh([sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "-m", "slow or not slow", f"--junitxml={xml}"], cwd=clone)   # -q comes from addopts
    R["pytest"] = {"returncode": p.returncode, "marker": "slow or not slow", "counts": counts(p.stdout, open(xml).read()),
                   "summary": next((l for l in reversed(p.stdout.splitlines()) if summary_counts(l)), "")}
    save()
    t = sh([sys.executable, "scripts/make_all_tables.py"], cwd=clone)
    R["make_all_tables"] = {"returncode": t.returncode, "same": sum(l.startswith("same") for l in t.stdout.splitlines()),
                            "mismatch": [l for l in t.stdout.splitlines() if l.startswith("MISMATCH")]}
    c = sh([sys.executable, "scripts/check_readme_numbers.py"], cwd=clone)
    R["check_readme_numbers"] = {"returncode": c.returncode, "last_line": c.stdout.strip().splitlines()[-1] if c.stdout.strip() else ""}
    save()
    print(json.dumps({k: R[k] for k in ("head", "pytest", "make_all_tables", "check_readme_numbers", "session_seconds")}, indent=1))


if __name__ == "__main__":
    main()
