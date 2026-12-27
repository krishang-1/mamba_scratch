"""scripts/analyze_ssd_tiles.py: summary of the Amendment 24 tile sweep, on synthetic timings with known ratios."""
import json
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
import analyze_ssd_tiles as a

CELLS = [(p, n, l) for p in ("fwd", "fwd+bwd") for n in (16, 64) for l in (256, 1024, 4096)]


def bench(path, ms):
    rows = [{"backend": "ssd_kernel", "pass": p, "n": n, "l": l, "median_ms": ms(p, n, l)} for p, n, l in CELLS]
    rows.append({"backend": "ssd_chunked", "pass": "fwd", "n": 16, "l": 256, "median_ms": 99.0})     # other backends are ignored
    pathlib.Path(path).write_text(json.dumps({"rows": rows}))


def test_ratios_to_the_faster_default_timing_and_shared_memory_failures(tmp_path):
    bench(tmp_path / "bench_32_32_4.json", lambda p, n, l: 2.0)
    bench(tmp_path / "bench_32_32_4_last.json", lambda p, n, l: 1.0 if n == 16 else 3.0)      # reference: 1.0 at n 16, 2.0 at n 64
    bench(tmp_path / "bench_16_16_2.json", lambda p, n, l: 0.5 if n == 16 else 4.0)            # ratios 0.5 (6 cells) and 2.0 (6 cells)
    tail = "triton.runtime.errors.OutOfResources: out of resource: shared memory, Required: 81920, Hardware limit: 65536. Reducing"
    sweep = {"pick": None, "why": "no setting faster than the default in every cell", "elapsed_s": 1.0,
             "settings": {"32_32_4": {"setting": [32, 32, 4], "ran": True, "tail": ""}, "16_16_2": {"setting": [16, 16, 2], "ran": True, "tail": ""},
                          "64_64_4": {"setting": [64, 64, 4], "ran": False, "tail": tail},
                          "32_32_4_last": {"setting": [32, 32, 4], "ran": True, "tail": ""}}}
    (tmp_path / "sweep_ssd_tiles.json").write_text(json.dumps(sweep))
    a.main(str(tmp_path), str(tmp_path / "out"))
    res = json.loads((tmp_path / "out.json").read_text())
    (row,) = res["rows"]
    assert row["setting"] == "16_16_2" and row["cells_faster"] == 6 and row["cells"] == 12
    assert abs(row["geo_mean_ratio"] - 1.0) < 1e-12 and row["worst_ratio"] == 2.0 and row["best_ratio"] == 0.5
    assert abs(res["default_repeat_max_rel_diff"] - 1.0) < 1e-12                                # 2.0 against 1.0 at n 16
    assert res["settings_ran"] == 2 and res["settings_total"] == 3
    assert res["not_run"] == [{"setting": "64_64_4", "reason": "shared memory: needs 81920 bytes, the GPU has 65536"}]
    md = (tmp_path / "out.md").read_text()
    assert "| 16_16_2 | 1.000 | 6 of 12 | 2.000 | 0.500 |" in md and "Settings timed: 2 of 3" in md
    assert math.isfinite(row["geo_mean_ratio"])
