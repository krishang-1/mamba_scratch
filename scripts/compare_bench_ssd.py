"""Two runs of scripts/bench_ssd.py side by side: per cell the median of each run, their ratio, and the kernel's speed-up over ssd_torch in each run.

    .venv\\Scripts\\python.exe scripts\\compare_bench_ssd.py BENCH_A.json BENCH_B.json OUT.md
"""
import json
import pathlib
import sys


def compare(a, b):
    ka = {(r["backend"], r["pass"], r["n"], r["l"]): r for r in a["rows"] if "median_ms" in r}
    kb = {(r["backend"], r["pass"], r["n"], r["l"]): r for r in b["rows"] if "median_ms" in r}
    rows = []
    for k in sorted(ka.keys() & kb.keys(), key=lambda k: (k[1] != "fwd", k[2], k[3], k[0])):
        rows.append({"backend": k[0], "pass": k[1], "n": k[2], "l": k[3], "a_ms": ka[k]["median_ms"], "b_ms": kb[k]["median_ms"],
                     "ratio_b_over_a": kb[k]["median_ms"] / ka[k]["median_ms"]})
    speed = {}
    for (backend, ps, n, l) in ka.keys() & kb.keys():
        if backend == "ssd_kernel" and ("ssd_torch", ps, n, l) in ka and ("ssd_torch", ps, n, l) in kb:
            speed[(ps, n, l)] = (ka[("ssd_torch", ps, n, l)]["median_ms"] / ka[(backend, ps, n, l)]["median_ms"],
                                 kb[("ssd_torch", ps, n, l)]["median_ms"] / kb[(backend, ps, n, l)]["median_ms"])
    return rows, speed


def main(pa, pb, out):
    rows, speed = compare(json.loads(pathlib.Path(pa).read_text()), json.loads(pathlib.Path(pb).read_text()))
    lines = [f"# SSD benchmark, two runs: A = {pathlib.Path(pa).parent.name}, B = {pathlib.Path(pb).parent.name} (median ms)", "", "| pass | n | L | backend | A | B | B / A |", "|---|---|---|---|---|---|---|"]
    lines += [f"| {r['pass']} | {r['n']} | {r['l']} | {r['backend']} | {r['a_ms']:.3f} | {r['b_ms']:.3f} | {r['ratio_b_over_a']:.3f} |" for r in rows]
    lines += ["", f"Largest |B / A - 1|: {max(abs(r['ratio_b_over_a'] - 1) for r in rows):.3f}", "",
              "## Kernel speed-up over ssd_torch (ssd_torch ms / kernel ms)", "", "| pass | n | L | run A | run B |", "|---|---|---|---|---|"]
    lines += [f"| {ps} | {n} | {l} | {sa:.2f} | {sb:.2f} |" for (ps, n, l), (sa, sb) in sorted(speed.items(), key=lambda kv: (kv[0][0] != "fwd", kv[0][1], kv[0][2]))]
    pathlib.Path(out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:4])
