"""Amendment 24: summary of the SSD kernel tile sweep (job ssdt, one T4), from its saved timings. Descriptive; the pick itself is
sweep_ssd_tiles.py's (a setting replaces the default only if faster in every benchmark cell).

    .venv\\Scripts\\python.exe scripts\\analyze_ssd_tiles.py RESULTS_DIR OUT_PREFIX     (writes OUT_PREFIX.json and OUT_PREFIX.md)

RESULTS_DIR holds sweep_ssd_tiles.json and bench_<BQ>_<BN>_<warps>.json per setting that ran (bench_32_32_4_last.json: the default
timed again at the end). Reference per cell = the faster of the default's two timings, as in the sweep. Per setting: time ratios to the
reference over the 12 cells, their geometric mean, the number of cells faster, the worst and best ratio.
"""
import json
import math
import re
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from sweep_ssd_tiles import DEFAULT, cells  # noqa: E402


def name(s):
    return "_".join(map(str, s))


def main(root, prefix):
    root = pathlib.Path(root)
    sweep = json.loads((root / "sweep_ssd_tiles.json").read_text())
    first, last = cells(root / f"bench_{name(DEFAULT)}.json"), cells(root / f"bench_{name(DEFAULT)}_last.json")
    ref = {c: min(first[c], last[c]) for c in first}
    rows, not_run = [], []
    for k, v in sweep["settings"].items():
        if not v["ran"]:
            m = re.search(r"out of resource: shared memory, Required: (\d+), Hardware limit: (\d+)", v["tail"])
            reason = f"shared memory: needs {m.group(1)} bytes, the GPU has {m.group(2)}" if m else "did not run"
            not_run.append({"setting": k, "reason": reason})
            continue
        if tuple(v["setting"]) == DEFAULT:
            continue
        t = cells(root / f"bench_{k}.json")
        r = [t[c] / ref[c] for c in sorted(ref)]
        rows.append({"setting": k, "geo_mean_ratio": math.exp(sum(map(math.log, r)) / len(r)), "cells_faster": sum(x < 1 for x in r),
                     "cells": len(r), "worst_ratio": max(r), "best_ratio": min(r)})
    rows.sort(key=lambda x: x["geo_mean_ratio"])
    spread = max(abs(first[c] / last[c] - 1) for c in first)
    res = {"pick": sweep["pick"], "why": sweep["why"], "default": name(DEFAULT), "default_repeat_max_rel_diff": spread,
           "settings_ran": len(rows) + 1, "settings_total": len({tuple(v["setting"]) for v in sweep["settings"].values()}), "not_run": not_run, "rows": rows,
           "elapsed_s": sweep["elapsed_s"]}
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1))
    md = [f"Pick: {sweep['pick']} ({sweep['why']}). Default {name(DEFAULT)}; its two timings differ by up to {100 * spread:.0f}% in one cell.",
          f"Settings timed: {res['settings_ran']} of {res['settings_total']}. Not run: " + "; ".join(f"{x['setting']} ({x['reason']})" for x in not_run) + ".", "",
          "| setting (BQ_BN_warps) | geometric mean time ratio | cells faster | worst ratio | best ratio |", "|---|---|---|---|---|"]
    md += [f"| {x['setting']} | {x['geo_mean_ratio']:.3f} | {x['cells_faster']} of {x['cells']} | {x['worst_ratio']:.3f} | {x['best_ratio']:.3f} |" for x in rows]
    pathlib.Path(prefix + ".md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
