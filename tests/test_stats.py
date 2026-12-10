import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "scripts"))
from stats import mean_ci, paired_diff_ci, t_crit, verdict  # noqa: E402


def test_interval_for_three_seeds():
    m, h = mean_ci([1.0, 2.0, 3.0])
    assert m == 2.0 and h == pytest.approx(4.303 * 1 / math.sqrt(3))       # sd 1, df 2: t = 4.303 (the plan's number)


def test_t_table_edges_and_large_df():
    assert t_crit(1) == 12.706 and t_crit(30) == 2.042
    assert abs(t_crit(31) - 2.040) < 0.003 and abs(t_crit(120) - 1.980) < 0.003   # true values 2.0395, 1.9799
    with pytest.raises(ValueError):
        t_crit(0)


def test_paired_difference_uses_only_shared_seeds_and_pairs_them():
    a, b = {0: 5.0, 1: 6.0, 2: 7.0, 3: 100.0}, {0: 4.0, 1: 5.1, 2: 6.0}
    m, h, n = paired_diff_ci(a, b)
    assert n == 3 and m == pytest.approx((1.0 + 0.9 + 1.0) / 3)
    assert h < 0.5                                       # pairing removes the seed-to-seed spread (unpaired sd is 1)
    assert verdict(m, h) == "first is larger"


def test_interval_containing_zero_is_not_resolved():
    m, h, _ = paired_diff_ci({0: 1.0, 1: 3.0, 2: 2.0}, {0: 2.0, 1: 2.0, 2: 2.5})
    assert verdict(m, h).startswith("not resolved")
