"""Mean and 95% t-interval over seeds, and paired differences by seed.

    .venv\\Scripts\\python.exe scripts\\stats.py results.json

results.json: {"config name": {"seed": value, ...}, ...}. With 3 seeds the t factor is 4.303, so intervals are wide;
that is what three seeds can support. A difference whose interval contains 0 is reported as "not resolved".
"""
import json
import math
import sys

# two-sided 95% Student-t critical values, df = 1..30 (standard table)
T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
       2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]


def t_crit(df: int) -> float:
    if df < 1:
        raise ValueError("need at least 2 values for an interval")
    return T95[df - 1] if df <= 30 else 1.96 + 2.4 / df       # large-df approximation (error < 0.002 for df > 30)


def mean_ci(values: list[float]) -> tuple[float, float]:
    """(mean, half-width of the 95% interval)."""
    n = len(values)
    if n < 2:
        raise ValueError("need at least 2 values for an interval")
    m = sum(values) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))
    return m, t_crit(n - 1) * sd / math.sqrt(n)


def paired_diff_ci(a: dict, b: dict) -> tuple[float, float, int]:
    """a - b over the seeds both have: (mean difference, half-width, n seeds)."""
    seeds = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in seeds]
    m, h = mean_ci(diffs)
    return m, h, len(seeds)


def verdict(mean: float, half: float) -> str:
    return "not resolved (interval includes 0)" if abs(mean) <= half else ("first is larger" if mean > 0 else "first is smaller")


def main(path: str) -> None:
    res = json.load(open(path))
    names = list(res)
    print(f"{'config':<24}{'n':>3}{'mean':>10}{'+-95%':>10}")
    for k in names:
        m, h = mean_ci(list(res[k].values()))
        print(f"{k:<24}{len(res[k]):>3}{m:>10.4f}{h:>10.4f}")
    print("\npaired differences by seed (first - second):")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            m, h, n = paired_diff_ci(res[a], res[b])
            print(f"{a} - {b}: {m:+.4f} +- {h:.4f} (n={n}) -> {verdict(m, h)}")


if __name__ == "__main__":
    main(sys.argv[1])
