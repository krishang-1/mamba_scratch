import math

import torch
import torch.nn.functional as F

from mamba import MambaConfig, MambaLM

TINY = MambaConfig.tiny()


def test_forward_shape_and_initial_loss():
    ids = torch.randint(TINY.vocab_size, (4, 33))
    logits = MambaLM(TINY)(ids[:, :-1])
    assert logits.shape == (4, 32, TINY.vocab_size)
    loss = F.cross_entropy(logits.flatten(0, 1), ids[:, 1:].flatten())
    assert abs(loss.item() - math.log(TINY.vocab_size)) < 0.1  # uniform prediction at init


def test_residual_projections_are_scaled_by_depth():
    def out_proj_std(n_layer):
        model = MambaLM(MambaConfig.tiny(n_layer=n_layer, d_model=64))
        return model.layers[0].mixer.out_proj.weight.std().item()

    assert abs(out_proj_std(1) / out_proj_std(4) - 2.0) < 0.1


def test_parameter_count():
    c, d, n = TINY, TINY.d_inner, TINY.d_state
    r = c.resolved_dt_rank
    mixer = (c.d_model * 2 * d + d * c.d_conv + d      # in_proj, conv (+ bias)
             + d * n + d + d * (r + 2 * n) + r * d + d  # A, D, x_proj, dt_proj (+ bias)
             + d * c.d_model)                           # out_proj
    expected = c.vocab_size * c.d_model + c.n_layer * (mixer + c.d_model) + c.d_model
    assert MambaLM(c).num_params() == expected          # head is tied: counted once


def test_causality():
    model = MambaLM(TINY)
    a = torch.randint(TINY.vocab_size, (1, 12))
    b = a.clone()
    b[0, 7] = (b[0, 7] + 1) % TINY.vocab_size
    la, lb = model(a), model(b)
    assert torch.equal(la[:, :7], lb[:, :7])
    assert not torch.allclose(la[:, 7], lb[:, 7])


def test_step_matches_forward_token_by_token():
    for dtype, tol in ((torch.float64, 1e-11), (torch.float32, 1e-4)):
        model = MambaLM(TINY).to(dtype)
        ids = torch.randint(TINY.vocab_size, (3, 24))
        full, states = model(ids), model.init_state(3)
        sizes = [t.shape for s in states for t in s]
        for t in range(ids.shape[1]):
            logits, states = model.step(ids[:, t], states)
            assert (logits - full[:, t]).norm() / full[:, t].norm() < tol, t
        assert [t.shape for s in states for t in s] == sizes  # constant memory per token


def test_every_parameter_gets_a_gradient_and_the_model_can_fit():
    model = MambaLM(TINY)
    ids = torch.randint(TINY.vocab_size, (2, 17))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    first = None
    for _ in range(40):
        loss = F.cross_entropy(model(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        if first is None:
            first = loss.item()
            for name, p in model.named_parameters():
                assert p.grad is not None and p.grad.isfinite().all(), name
                assert p.grad.abs().max() > 0, name
        opt.step()
    assert loss.item() < 0.1 * first
