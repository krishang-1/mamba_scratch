import pytest
import torch

from mamba import MambaConfig, MambaLM
from mamba.baseline import TransformerLM, match_to_mamba
from mamba.data import InductionTask, induction_batch, solve_induction
from mamba.eval import eval_lengths, wilson_interval


def test_wilson_interval_values():
    lo, hi = wilson_interval(500, 1000)
    assert (round(lo, 3), round(hi, 3)) == (0.469, 0.531)
    lo, hi = wilson_interval(0, 1000)
    assert lo == 0 and 0.003 < hi < 0.005                   # does not collapse to a zero-width interval at 0
    lo, hi = wilson_interval(1000, 1000)
    assert hi == pytest.approx(1.0) and 0.995 < lo < 0.997


class Oracle(torch.nn.Module):
    """Logits that put all mass on the right answer of induction heads: scores 100% by construction."""
    def __init__(self, vocab):
        super().__init__()
        self.vocab = vocab
        self.w = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        task = InductionTask(seq_len=x.shape[1], vocab=self.vocab)
        ans = solve_induction(x, task)
        logits = torch.zeros(*x.shape, self.vocab)
        idx = ans.clamp(min=0)
        logits.scatter_(-1, idx.unsqueeze(-1), 10.0 * (ans >= 0).unsqueeze(-1).float())
        return logits + 0 * self.w


def make_task(L):
    task = InductionTask(seq_len=L, vocab=16)
    return lambda bs, i: induction_batch(task, bs, 3, "eval", i)


def test_eval_lengths_counts_and_oracle_scores_one():
    res = eval_lengths(Oracle(16), make_task, [16, 64], n_min=100, token_budget=64 * 40, max_batch=64)
    assert res[16]["batch"] == 64 and res[16]["n_seq"] == 128 and res[64]["batch"] == 40 and res[64]["n_seq"] == 120   # whole batches, at least n_min
    assert all(r["seq_acc"] == 1.0 and r["token_acc"] == 1.0 for r in res.values())
    assert res[64]["seq_acc_interval"][0] > 0.95


def test_same_sequences_for_both_models_and_chance_for_untrained():
    torch.manual_seed(0)
    mcfg = MambaConfig(d_model=16, n_layer=1, vocab_size=16, d_state=4, scan="fast")
    m, t = MambaLM(mcfg), TransformerLM(match_to_mamba(mcfg, 16, 1, 2, tol=0.5))
    seen = []
    def spy(L):
        inner = make_task(L)
        def f(bs, i):
            x, y = inner(bs, i)
            seen.append((L, bs, i, x.sum().item()))
            return x, y
        return f
    a, b = eval_lengths(m, spy, [32], n_min=64), eval_lengths(t, spy, [32], n_min=64)
    assert seen[: len(seen) // 2] == seen[len(seen) // 2:]           # identical batches for both models
    for r in (a[32], b[32]):
        assert 0.0 <= r["seq_acc"] <= 0.3                          # untrained: near chance (1/15)
    assert a[32]["n_target_tokens"] == a[32]["n_seq"]              # one target per induction sequence
