"""SSD kernel tile sweep (Amendment 24) on one GPU: time every setting on the benchmark's shapes, pick by the rule fixed in advance, and
run the full SSD GPU test file with the pick.

    python scripts/sweep_ssd_tiles.py OUT_DIR --cap-s CAP

Settings: row tile cap TQ in {16, 32, 64} x p tile cap TP in {16, 32, 64} x warps W in {2, 4, 8} (27, the default (32, 32, 4) among them),
each timed by scripts/bench_ssd.py --backends ssd_kernel (b 2, h 8, p 64, n in {16, 64}, l in {256, 1024, 4096}, chunk 64, fp32; forward
and forward + backward: 12 cells; median of 20 calls after 3 warm-ups) in its own process with MAMBA_SSD_TILE_Q/_P/_WARPS set. A setting
that fails (for example Triton's out-of-resources error: the tiles need more shared memory than the T4 has) is recorded as "did not run".
The default is timed first and again last; the reference per cell is the faster of its two medians.
Rule: a setting is a candidate only if its median is below the reference in every one of the 12 cells. Candidates are ordered by the
geometric mean of their 12 time ratios; at most 3, in that order, get the full SSD GPU test file (tests/test_ssd_kernel.py) with their
setting, unchanged tolerances; the first with 38 passed and 0 failed is the pick. No candidate, or none passing: the default stays.
Budget: a setting or test run starts only if the elapsed time + 1.5 x its estimate (the mean time of the settings so far, 60 s before the
first; 150 s for a test run) is within --cap-s. Writes OUT_DIR/sweep_ssd_tiles.json; the default changes only by a later commit.
"""
import argparse
import itertools
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
DEFAULT = (32, 32, 4)
SETTINGS = [s for s in itertools.product((16, 32, 64), (16, 32, 64), (2, 4, 8))]
TESTS_NEEDED, TEST_EST, FIRST_EST = 38, 150.0, 60.0


def env(s):
    return {**os.environ, "PYTHONPATH": str(ROOT), "MAMBA_SSD_TILE_Q": str(s[0]), "MAMBA_SSD_TILE_P": str(s[1]), "MAMBA_SSD_WARPS": str(s[2])}


def cells(bench_json):
    """{(pass, n, l): median_ms} of the ssd_kernel rows."""
    rows = json.loads(pathlib.Path(bench_json).read_text())["rows"]
    return {(r["pass"], r["n"], r["l"]): r["median_ms"] for r in rows if r["backend"] == "ssd_kernel" and "median_ms" in r}


def candidates(times, ref):
    """Settings faster than the reference in every cell, ordered by the geometric mean of their time ratios."""
    out = []
    for s, t in times.items():
        if s == DEFAULT or t is None or set(t) != set(ref):
            continue
        ratios = [t[c] / ref[c] for c in ref]
        if all(r < 1 for r in ratios):
            out.append((math.exp(sum(map(math.log, ratios)) / len(ratios)), s))
    return [s for _, s in sorted(out)]


def test_counts(text):
    """(passed, failed) from pytest's summary line."""
    p = re.search(r"(\d+) passed", text)
    f = re.search(r"(\d+) failed", text)
    return (int(p.group(1)) if p else 0), (int(f.group(1)) if f else 0)


def main(out, cap):
    out = pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    t0, res = time.time(), {"settings": {}, "order": [], "budget_stop": None, "tests": []}
    order = [DEFAULT] + [s for s in SETTINGS if s != DEFAULT] + [DEFAULT]
    spent = []

    def save():
        res["elapsed_s"] = round(time.time() - t0, 1)
        (out / "sweep_ssd_tiles.json").write_text(json.dumps(res, indent=1))
    times, default_runs = {}, []
    for i, s in enumerate(order):
        est = sum(spent) / len(spent) if spent else FIRST_EST
        if time.time() - t0 + 1.5 * est > cap:
            res["budget_stop"] = {"at": list(s), "index": i}
            break
        f = out / f"bench_{s[0]}_{s[1]}_{s[2]}{'_last' if i and s == DEFAULT else ''}.json"
        c0 = time.time()
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "bench_ssd.py"), str(f), "--backends", "ssd_kernel"], cwd=ROOT, env=env(s),
                           capture_output=True, text=True)
        spent.append(time.time() - c0)
        key = "_".join(map(str, s)) + ("_last" if i and s == DEFAULT else "")
        ok = r.returncode == 0 and f.exists()
        res["settings"][key] = {"setting": list(s), "seconds": round(spent[-1], 1), "ran": ok, "tail": "" if ok else (r.stderr or r.stdout)[-600:]}
        res["order"].append(key)
        if ok:
            t = cells(f)
            if s == DEFAULT:
                default_runs.append(t)
            else:
                times[s] = t
        save()
    if len(default_runs) < 1:
        res["pick"], res["why"] = None, "the default did not run"
        save()
        return res
    ref = {c: min(d[c] for d in default_runs) for c in default_runs[0]}
    res["reference_ms"] = {f"{p} n{n} l{l}": v for (p, n, l), v in ref.items()}
    res["default_runs"] = len(default_runs)
    cand = candidates(times, ref)[:3]
    res["candidates"] = [list(s) for s in cand]
    res["pick"], res["why"] = None, "no setting faster than the default in every cell" if not cand else "no candidate passed every GPU test"
    for s in cand:
        if time.time() - t0 + 1.5 * TEST_EST > cap:
            res["budget_stop"] = res["budget_stop"] or {"at": list(s), "tests": True}
            res["why"] = "budget rule before a candidate's tests"
            break
        c0 = time.time()
        r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_ssd_kernel.py", "-q", "-p", "no:cacheprovider"], cwd=ROOT, env=env(s),
                           capture_output=True, text=True)
        passed, failed = test_counts(r.stdout)
        res["tests"].append({"setting": list(s), "passed": passed, "failed": failed, "returncode": r.returncode, "seconds": round(time.time() - c0, 1),
                             "tail": r.stdout[-1500:]})
        save()
        if passed >= TESTS_NEEDED and failed == 0 and r.returncode == 0:
            res["pick"], res["why"] = list(s), "fastest candidate in every cell that passed every GPU test"
            break
    save()
    print(json.dumps({k: res[k] for k in ("pick", "why", "candidates", "budget_stop", "elapsed_s")}), flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cap-s", type=float, required=True)
    a = ap.parse_args()
    main(a.out, a.cap_s)
