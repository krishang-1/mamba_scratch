"""Amendment 20: the reading of the factorial MQAR format ablation (CPU, tiny scale, transformer only; exploratory).

    .venv\\Scripts\\python.exe scripts\\analyze_mqar_ablation.py RUN_DIR [RUN_DIR ...] OUT_PREFIX   (writes OUT_PREFIX.json and OUT_PREFIX.md)

RUN_DIR holds scripts/mqar_ablation.py's <cell>_s<seed>.json files. Learned = query token accuracy >= 0.9 (the rule of scripts/mqar_format_check.py).
Per factor F (fixed before the runs):
  sufficient  : switching F alone to the Zoology level, from our format, gives a learned run in every seed;
  necessary   : switching F alone back to our level, from the Zoology format, gives a run that is not learned in every seed;
  main effect : mean over seeds and over the 4 pairs of cells that differ only in F of (token accuracy at Zoology level - at our level); descriptive.
The corners must first reproduce the gap (ours not learned, Zoology learned) in a seed for that seed to count; seeds where they do not are named
and left out of "sufficient" and "necessary".
"""
import itertools
import json
import pathlib
import sys

FACTORS = ("all_queried", "echo_value", "power_law")
LEARNED = 0.9


def load(root):
    return [json.loads(p.read_text()) for p in sorted(pathlib.Path(root).glob("*_s*.json"))]


def key(r):
    return tuple(r[f] for f in FACTORS)


def analyse(recs):
    by = {(key(r), r["seed"]): r for r in recs}
    seeds = sorted({r["seed"] for r in recs})
    learned = lambda c, s: by[(c, s)]["token_acc"] >= LEARNED
    ours, zoo = (False,) * 3, (True,) * 3
    complete = [s for s in seeds if all((c, s) in by for c in itertools.product([False, True], repeat=3))]
    gap = [s for s in complete if not learned(ours, s) and learned(zoo, s)]
    res = {"threshold": LEARNED, "seeds": seeds, "complete_seeds": complete, "seeds_with_gap": gap,
           "seeds_without_gap": [s for s in complete if s not in gap], "factors": {}}
    for i, f in enumerate(FACTORS):
        on = tuple(j == i for j in range(3))                       # only F at the Zoology level
        off = tuple(j != i for j in range(3))                      # only F at our level
        diffs = []
        for s in complete:
            for rest in itertools.product([False, True], repeat=2):
                lo, hi = list(rest), list(rest)
                lo.insert(i, False)
                hi.insert(i, True)
                diffs.append(by[(tuple(hi), s)]["token_acc"] - by[(tuple(lo), s)]["token_acc"])
        res["factors"][f] = {
            "switched_on_from_ours": {s: by[(on, s)]["token_acc"] for s in complete},
            "switched_off_from_zoology": {s: by[(off, s)]["token_acc"] for s in complete},
            "sufficient": bool(gap) and all(learned(on, s) for s in gap),
            "necessary": bool(gap) and all(not learned(off, s) for s in gap),
            "main_effect_token_acc": sum(diffs) / len(diffs) if diffs else None}
    return res


def table(recs):
    seeds = sorted({r["seed"] for r in recs})
    by = {(key(r), r["seed"]): r for r in recs}
    out = ["| every pair queried | value after query key | power-law positions | " + " | ".join(f"token acc s{s} (seq acc)" for s in seeds) + " |",
           "|---|---|---|" + "---|" * len(seeds)]
    for c in itertools.product([False, True], repeat=3):
        cells = [f"{by[(c, s)]['token_acc']:.3f} ({by[(c, s)]['seq_acc']:.3f})" if (c, s) in by else "not run" for s in seeds]
        out.append("| " + " | ".join("yes" if v else "no" for v in c) + " | " + " | ".join(cells) + " |")
    return "\n".join(out) + "\n"


def main(roots, prefix):
    """roots: one run folder or several (Amendment 25 adds seeds 2 to 7 in a second folder); a run present twice is an error."""
    recs = [r for root in ([roots] if isinstance(roots, str) else roots) for r in load(root)]
    ids = [(r["cell"], r["seed"]) for r in recs]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise SystemExit(f"runs in more than one folder: {dup}")
    res = {**analyse(recs), "runs": recs}
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1))
    pathlib.Path(prefix + ".md").write_text(table(recs))
    for f, v in res["factors"].items():
        print(f, "sufficient" if v["sufficient"] else "-", "necessary" if v["necessary"] else "-", f"main effect {v['main_effect_token_acc']}")


if __name__ == "__main__":
    main(sys.argv[1:-1], sys.argv[-1])
