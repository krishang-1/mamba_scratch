import math

import pytest
import torch
import torch.nn.functional as F

from mamba import MambaConfig, MambaLM
from mamba.baseline import (KVCache, TransformerLM, apply_rope, mamba_params, match_to_mamba, rope_tables,
                            transformer_params)
from mamba.config import TransformerConfig

TINY = TransformerConfig.tiny()


def test_forward_shape_and_initial_loss():
    ids = torch.randint(TINY.vocab_size, (4, 33))
    logits = TransformerLM(TINY)(ids[:, :-1])
    assert logits.shape == (4, 32, TINY.vocab_size)
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
    assert abs(loss.item() - math.log(TINY.vocab_size)) < 0.1


def test_causality():
    model = TransformerLM(TINY).eval()
    a = torch.randint(TINY.vocab_size, (1, 12))
    b = a.clone()
    b[0, 7:] = (b[0, 7:] + 1) % TINY.vocab_size
    la, lb = model(a), model(b)
    torch.testing.assert_close(la[:, :7], lb[:, :7])
    assert (la[:, 7:] - lb[:, 7:]).abs().max() > 1e-4          # and the test can see a change


def test_kv_cache_matches_full_forward():
    model = TransformerLM(TINY).eval()
    ids = torch.randint(TINY.vocab_size, (3, 14))
    full = model(ids)
    caches = model.init_cache(3, 20)
    steps = []
    for t in range(14):
        logits, caches = model.step(ids[:, t], caches)
        steps.append(logits)
    torch.testing.assert_close(torch.stack(steps, 1), full, rtol=1e-4, atol=1e-5)
    assert caches[0].length == 14


def test_cache_overflow_is_an_error():
    model = TransformerLM(TINY)
    caches = model.init_cache(1, 2)
    for _ in range(2):
        _, caches = model.step(torch.zeros(1, dtype=torch.long), caches)
    with pytest.raises(ValueError, match="full"):
        model.step(torch.zeros(1, dtype=torch.long), caches)


def test_attention_matches_a_hand_written_softmax():
    """Oracle without SDPA: softmax(q k^T / sqrt(hd) + causal mask) v, from the module's own q, k, v and RoPE."""
    model = TransformerLM(TransformerConfig.tiny(n_layer=1)).eval()
    attn = model.layers[0].attn
    x = torch.randn(2, 9, TINY.d_model)
    q, k, v = attn._split(x)
    cos, sin = rope_tables(attn.hd, torch.arange(9), attn.base)
    q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
    scores = q @ k.transpose(-1, -2) / math.sqrt(attn.hd)
    scores = scores.masked_fill(torch.triu(torch.ones(9, 9, dtype=torch.bool), 1), float("-inf"))
    expected = attn.out((scores.softmax(-1) @ v).transpose(1, 2).reshape(2, 9, -1))
    torch.testing.assert_close(attn(x), expected, rtol=1e-5, atol=1e-6)


def test_rope_scores_depend_only_on_relative_position():
    hd = 8
    q, k = torch.randn(1, 1, 1, hd), torch.randn(1, 1, 1, hd)

    def score(i, j):
        ci, si = rope_tables(hd, torch.tensor([i]), 10000.0)
        cj, sj = rope_tables(hd, torch.tensor([j]), 10000.0)
        return (apply_rope(q, ci, si) * apply_rope(k, cj, sj)).sum()

    torch.testing.assert_close(score(5, 2), score(105, 102), rtol=1e-4, atol=1e-5)
    assert abs(score(5, 2) - score(5, 3)) > 1e-3           # a different offset does change it


def test_parameter_count_formula():
    for cfg in (TINY, TransformerConfig(d_model=32, n_layer=3, n_head=4, vocab_size=17, d_ff=40)):
        assert TransformerLM(cfg).num_params() == transformer_params(cfg)


def test_mamba_param_formula_matches_the_model():
    cfg = MambaConfig.tiny()
    assert MambaLM(cfg).num_params() == mamba_params(cfg)


@pytest.mark.parametrize("mcfg,d,layers,heads", [
    (MambaConfig(d_model=64, n_layer=2, vocab_size=16), 64, 2, 4),
    (MambaConfig(d_model=128, n_layer=4, vocab_size=256), 128, 4, 4),
    (MambaConfig(d_model=256, n_layer=8, vocab_size=1024), 256, 8, 8)])
def test_matched_configs_agree_within_3_percent(mcfg, d, layers, heads):
    tcfg = match_to_mamba(mcfg, d, layers, heads)
    t, m = TransformerLM(tcfg).num_params(), MambaLM(mcfg).num_params()
    assert abs(t - m) / m <= 0.03


def test_matching_refuses_the_impossible():
    with pytest.raises(ValueError):
        match_to_mamba(MambaConfig(d_model=16, n_layer=1, vocab_size=16), 128, 4, 4)


def test_config_validation():
    with pytest.raises(ValueError):
        TransformerConfig(d_model=30, n_head=4)
    with pytest.raises(ValueError):
        TransformerConfig(d_model=12, n_head=4)   # head size 3 is odd


def test_rope_angles_match_the_formula():
    """theta_i = base^(-2i/hd): pair i of the vector at position pos is rotated by pos * theta_i (hand-computed here)."""
    hd, pos, base = 8, 3, 10000.0
    cos, sin = rope_tables(hd, torch.tensor([pos]), base)
    for i in range(hd // 2):
        theta = base ** (-2 * i / hd)
        assert cos[0, i].item() == pytest.approx(math.cos(pos * theta), abs=1e-6)
        assert sin[0, i].item() == pytest.approx(math.sin(pos * theta), abs=1e-6)
    x = torch.zeros(1, 1, 1, hd)
    x[..., 0] = 1.0                                              # pair (x_0, x_4)
    out = apply_rope(x, cos, sin)
    assert out[0, 0, 0, 0].item() == pytest.approx(math.cos(pos), abs=1e-6)
    assert out[0, 0, 0, hd // 2].item() == pytest.approx(math.sin(pos), abs=1e-6)   # counter-clockwise rotation


def test_swiglu_on_a_hand_computed_case():
    from mamba.baseline import SwiGLU
    m = SwiGLU(TransformerConfig(d_model=2, n_layer=1, n_head=1, vocab_size=4, d_ff=2))
    with torch.no_grad():
        m.w1.weight.copy_(torch.eye(2)), m.w3.weight.copy_(torch.eye(2)), m.w2.weight.copy_(torch.eye(2))
    out = m(torch.tensor([[1.0, 2.0]]))
    silu = lambda v: v / (1 + math.exp(-v))
    assert out[0].tolist() == pytest.approx([silu(1.0) * 1.0, silu(2.0) * 2.0], abs=1e-6)     # silu(w1 x) * (w3 x)


def test_head_is_tied_to_the_embedding():
    model = TransformerLM(TINY)
    model._head(torch.randn(2, 3, TINY.d_model)).sum().backward()      # nothing here touches the embedding as an input
    assert model.embed.weight.grad is not None and model.embed.weight.grad.abs().sum() > 0
    assert not any(n.startswith("head") for n, _ in model.named_parameters())


def test_residual_output_projections_are_scaled_by_depth():
    def std(n_layer):
        m = TransformerLM(TransformerConfig(d_model=64, n_layer=n_layer, n_head=2, vocab_size=16))
        return m.layers[0].attn.out.weight.std().item(), m.layers[0].mlp.w2.weight.std().item()

    for a, b in zip(std(1), std(8)):
        assert abs(a / b - math.sqrt(8)) < 0.25                  # 1/sqrt(2 n_layer): ratio sqrt(2*8)/sqrt(2*1)
