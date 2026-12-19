"""E3 all-fixed arm (Job L, REPORT section 10): per-seed sequence and token accuracy of the Selective Copying runs with delta, B and C all fixed.

    .venv\\Scripts\\python.exe scripts\\analyze_allfixed.py results\\e3_allfixed_runs results\\e3_allfixed_analysis.json
"""
import json
import pathlib
import sys


def main(runs, out):
    seeds = {}
    for d in sorted(pathlib.Path(runs).iterdir()):
        s = json.loads((d / "summary.json").read_text())
        seeds[str(s["seed"])] = {"run": d.name, "seq_acc": s["seq_acc"], "token_acc": s["token_acc"]}
    r = {"source": "results/" + pathlib.Path(runs).name, "seeds": seeds,
         "token_acc_rounded": [round(v["token_acc"], 3) for v in seeds.values()], "seq_acc_rounded": [round(v["seq_acc"], 3) for v in seeds.values()]}
    pathlib.Path(out).write_text(json.dumps(r, indent=1) + "\n")


if __name__ == "__main__":
    main(*sys.argv[1:3])
