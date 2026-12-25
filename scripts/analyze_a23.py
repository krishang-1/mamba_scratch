"""Amendment 23 tables: how often each model learns MQAR at 16 pairs (Zoology format, lr 3e-3, up to 90,000 steps, early stop).

    .venv\\Scripts\\python.exe scripts\\analyze_a23.py RUNS_DIR RECORD_JSON N OUT_PREFIX

A run "learned" if it stopped early (two consecutive check evals at sequence accuracy >= 0.99) or its scored eval (1,024 sequences) has
sequence accuracy >= 0.9. Primary endpoint: the learned counts of the two models, two-sided Fisher exact test, alpha 0.05, "resolved" only
if p < 0.05; each model's success rate with a Clopper-Pearson 95% interval. Computed only when all 2N runs finished and are healthy
(Amendment 4a, from the job record); otherwise the table says how many are missing or failed and gives no test. Secondary (reported, not
used for the verdict): the step of the first check eval at sequence accuracy >= 0.9, median over the learned runs; mean scored accuracy.
Writes OUT_PREFIX.json and OUT_PREFIX.md. The exact tests are written out here (no scipy) and checked against published values in tests.
"""
import json
import math
import pathlib
import statistics
import sys

MODELS = ("mamba", "transformer")
FIRST_SEED = 4
LEARNED_AT, ALPHA = 0.9, 0.05


def hyper(x, r1, r2, c1):
    """P(X = x) for the top-left cell of a 2x2 table with row sums r1, r2 and first column sum c1 (all margins fixed)."""
    return math.comb(r1, x) * math.comb(r2, c1 - x) / math.comb(r1 + r2, c1)


def fisher_two_sided(a, b, c, d):
    """Two-sided Fisher exact p for [[a, b], [c, d]]: the sum of the probabilities of all tables with these margins that are no more
    likely than the observed one (relative tolerance 1e-7, as R's fisher.test)."""
    r1, r2, c1 = a + b, c + d, a + c
    lo, hi = max(0, c1 - r2), min(r1, c1)
    p0 = hyper(a, r1, r2, c1)
    return min(1.0, sum(p for p in (hyper(x, r1, r2, c1) for x in range(lo, hi + 1)) if p <= p0 * (1 + 1e-7)))


def binom_cdf(x, n, p):
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(0, x + 1))


def clopper_pearson(x, n, alpha=ALPHA):
    """Exact interval: lower p with P(X >= x | p) = alpha/2, upper p with P(X <= x | p) = alpha/2 (bisection, 60 halvings)."""
    def solve(f):                                                    # f increasing in p, root in [0, 1]
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
        return (lo + hi) / 2
    lower = 0.0 if x == 0 else solve(lambda p: (1 - binom_cdf(x - 1, n, p)) - alpha / 2)
    upper = 1.0 if x == n else solve(lambda p: alpha / 2 - binom_cdf(x, n, p))
    return lower, upper


def power(n, p1, p2, alpha=ALPHA):
    """Probability that the two-sided Fisher test at alpha rejects with n runs per model and true success rates p1, p2 (exact enumeration)."""
    pm = [math.comb(n, i) * p1 ** i * (1 - p1) ** (n - i) for i in range(n + 1)]
    pt = [math.comb(n, i) * p2 ** i * (1 - p2) ** (n - i) for i in range(n + 1)]
    return sum(pm[a] * pt[c] for a in range(n + 1) for c in range(n + 1) if fisher_two_sided(a, n - a, c, n - c) < alpha)


def first_check_at(run_dir, t=LEARNED_AT):
    p = pathlib.Path(run_dir) / "metrics.jsonl"
    ev = [e for e in map(json.loads, p.open()) if "eval_seq_acc" in e] if p.exists() else []
    return next((e["step"] for e in ev if e["eval_seq_acc"] >= t), None)


def learned(summary):
    return summary.get("early_stopped_at") is not None or summary["seq_acc"] >= LEARNED_AT


def main(root, record, n, prefix):
    root, n = pathlib.Path(root), int(n)
    rec = json.loads(pathlib.Path(record).read_text())
    rows, problems = [], []
    for s in range(FIRST_SEED, FIRST_SEED + n):
        for m in MODELS:
            run = f"e4z_{m}_p16_lr0.003_s{s}"
            r = rec["runs"].get(run, {})
            sp = root / run / "summary.json"
            if r.get("status") != "done" or not sp.exists():
                problems.append(f"{run}: {r.get('status', 'not started')}")
                rows.append({"run": run, "model": m, "seed": s, "status": r.get("status", "not started")})
                continue
            sm, h = json.loads(sp.read_text()), r.get("health", {"failed": True})
            if h["failed"]:
                problems.append(f"{run}: numerically failed ({', '.join(h.get('reasons', []))})")
            rows.append({"run": run, "model": m, "seed": s, "status": "done", "healthy": not h["failed"], "seq_acc": sm["seq_acc"], "token_acc": sm["token_acc"],
                         "steps_done": sm.get("steps_done"), "early_stopped_at": sm.get("early_stopped_at"), "learned": learned(sm),
                         "first_check_0p9": first_check_at(root / run), "min_loss_scale": h.get("min_loss_scale")})
    fin = [r for r in rows if r["status"] == "done"]
    by = {m: [r for r in fin if r["model"] == m] for m in MODELS}
    res = {"n_per_model": n, "rows": rows, "problems": problems, "learned_counts": {m: sum(r["learned"] for r in by[m]) for m in MODELS},
           "finished": {m: len(by[m]) for m in MODELS},
           "mean_scored_seq_acc": {m: statistics.mean(r["seq_acc"] for r in by[m]) if by[m] else None for m in MODELS},
           "median_first_check_0p9_learned": {m: statistics.median([r["first_check_0p9"] for r in by[m] if r["learned"] and r["first_check_0p9"] is not None] or [None]) for m in MODELS}}
    if problems:
        res["verdict"] = f"no verdict: {len(problems)} of {2 * n} runs not finished or not healthy"
    else:
        a, c = res["learned_counts"]["mamba"], res["learned_counts"]["transformer"]
        p = fisher_two_sided(a, n - a, c, n - c)
        res["fisher_p"] = p
        res["clopper_pearson_95"] = {m: clopper_pearson(res["learned_counts"][m], n) for m in MODELS}
        res["verdict"] = ("resolved: the success rates differ" if p < ALPHA else "not resolved") + f" (Fisher two-sided p = {p:.4f}, alpha {ALPHA})"
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1))
    L = [f"# Amendment 23: learning success at 16 pairs, {n} seeds per model (seeds {FIRST_SEED} to {FIRST_SEED + n - 1})", "",
         f"**{res['verdict']}**", "",
         "| seed | model | scored seq acc (token) | learned | early stop at | first check >= 0.9 | steps done | healthy |", "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if r["status"] != "done":
            L.append(f"| {r['seed']} | {r['model']} | {r['status']} | | | | | |")
            continue
        L.append(f"| {r['seed']} | {r['model']} | {r['seq_acc']:.3f} ({r['token_acc']:.3f}) | {'yes' if r['learned'] else 'no'} | {r['early_stopped_at'] or '-'} | "
                 f"{r['first_check_0p9'] or 'never'} | {r['steps_done']} | {'yes' if r['healthy'] else 'no'} |")
    L += ["", "| model | finished | learned | success rate (Clopper-Pearson 95%) | mean scored seq acc | median first check >= 0.9 (learned runs) |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        ci = res.get("clopper_pearson_95", {}).get(m)
        rate = f"{res['learned_counts'][m] / n:.3f} ({ci[0]:.3f} to {ci[1]:.3f})" if ci else "-"
        mean = res["mean_scored_seq_acc"][m]
        L.append(f"| {m} | {res['finished'][m]} of {n} | {res['learned_counts'][m]} | {rate} | {'-' if mean is None else f'{mean:.3f}'} | {res['median_first_check_0p9_learned'][m] or '-'} |")
    if problems:
        L += ["", "Not finished or not healthy: " + "; ".join(problems)]
    pathlib.Path(prefix + ".md").write_text("\n".join(L) + "\n")
    print(res["verdict"])


if __name__ == "__main__":
    main(*sys.argv[1:5])
