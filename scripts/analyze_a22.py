"""Amendment 22 tables: C6 in the Zoology format at 16 and 64 pairs, lr 3e-3, 90,000 steps, seeds 1 to 3, read by the rule of Amendment 17c
(`c6_rule_as_c1` and `per_pairs` in scripts/analyze_e4.py, unchanged).

    .venv\\Scripts\\python.exe scripts\\analyze_a22.py RUNS_DIR RECORD_JSON OUT_PREFIX

Health per run (Amendment 4a) comes from the job's own record, which was computed on Kaggle with the checkpoints (they are not downloaded): a run
the record marks failed counts as failed even if its loss scales alone would pass. A pair count with no run is listed with the record's reason.
Writes OUT_PREFIX.json and OUT_PREFIX.md. The learning-step table (first eval at sequence accuracy >= 0.5 and >= 0.9) was added on 2026-12-25
after the results were read; it is descriptive and no rule uses it.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import analyze_e4 as e4

PAIRS = (16, 64)


def first_steps(run_dir):
    """Step of the first periodic eval at sequence accuracy >= 0.5 and >= 0.9 (None if never), from metrics.jsonl."""
    ev = [e for e in map(json.loads, open(pathlib.Path(run_dir) / "metrics.jsonl")) if "eval_seq_acc" in e]
    return {t: next((e["step"] for e in ev if e["eval_seq_acc"] >= t), None) for t in (0.5, 0.9)}


def main(root, record, prefix):
    rec = json.loads(pathlib.Path(record).read_text())
    health = {r["run"]: r["health"] for r in rec["runs"]}
    runs = e4.load(root, "e4z")
    for (m, p), cell in runs.items():
        for s, r in cell.items():
            h = health.get(f"e4z_{m}_p{p}_lr0.003_s{s}")
            r["failed"] = True if h is None or h["failed"] else r["failed"]      # a run the record does not know is not counted as healthy
    res = {"by_pairs": {}, "not_run": rec.get("not_run", []), "health": health,
           "first_steps": {d.name: first_steps(d) for d in sorted(pathlib.Path(root).glob("e4z_*")) if (d / "metrics.jsonl").exists()}}
    for p in PAIRS:
        if any(k[1] == p for k in runs):
            res["by_pairs"][p] = {**e4.per_pairs(runs, p), "c6_rule_as_c1": e4.c6_rule_as_c1(runs, p)}
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1, default=str))
    lines = ["# Amendment 22: C6 in the Zoology format, lr 3e-3, 90,000 steps, seeds 1 to 3", ""]
    for p in PAIRS:
        r = res["by_pairs"].get(p)
        if r is None:
            why = "; ".join(sorted({x["reason"] for x in res["not_run"] if x["pairs"] == p})) or "no run"
            lines += [f"## {p} pairs: not run ({why})", ""]
            continue
        lines += [f"## {p} pairs: C6 rule (17c): **{r['c6_rule_as_c1']}**", "",
                  "| seed | Mamba seq acc (token acc) | transformer seq acc (token acc) | Mamba min loss scale | transformer min loss scale | both healthy |",
                  "|---|---|---|---|---|---|"]
        for s in sorted(set(r["mamba"]["seeds"]) | set(r["transformer"]["seeds"])):
            cells, scales, ok = [], [], True
            for m in ("mamba", "transformer"):
                h = health.get(f"e4z_{m}_p{p}_lr0.003_s{s}", {"failed": True})
                ok = ok and not h["failed"] and s in r[m]["seeds"]
                cells.append(f"{r[m]['seq_acc'][s]:.3f} ({r[m]['token_acc'][s]:.3f})" if s in r[m]["seeds"] else "not run")
                scales.append(f"{h['min_loss_scale']:g}" if h.get("min_loss_scale") is not None else "-")
            lines.append(f"| {s} | {cells[0]} | {cells[1]} | {scales[0]} | {scales[1]} | {'yes' if ok else 'no'} |")
        for key, label in (("paired_seq_acc", "sequence"), ("paired_token_acc", "token")):
            if key in r:
                d = r[key]
                lines.append(f"\nPaired {label} accuracy difference, Mamba minus transformer: {d['mean']:+.3f} +- {d['half_width_95']:.3f} (95% t, n = {d['n']}): {d['reading']}")
        lines += ["", f"Status: {r['status']}", "", "First periodic eval (every 2,500 steps) at sequence accuracy >= 0.5 and >= 0.9 (descriptive, not part of any rule):", "",
                  "| run | >= 0.5 | >= 0.9 |", "|---|---|---|"]
        for n, f in res["first_steps"].items():
            if f"_p{p}_" in n:
                lines.append(f"| {n} | {f[0.5] or 'never'} | {f[0.9] or 'never'} |")
        lines.append("")
    pathlib.Path(prefix + ".md").write_text("\n".join(lines) + "\n")
    for p, r in res["by_pairs"].items():
        print(p, r["c6_rule_as_c1"])


if __name__ == "__main__":
    main(*sys.argv[1:4])
