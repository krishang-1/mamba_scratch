"""Standalone reproduction (plain PyTorch, no repo imports): torch.amp.GradScaler at a tiny loss scale reports found_inf = 0 and the optimizer step then
writes non-finite values into the parameters, although nothing overflowed.

    python gradscaler_nan_repro.py [cpu|cuda]

Why: unscale_ tests the SCALED gradients for non-finite values and only then multiplies them by 1/scale. At a scale below 2^-128 (2.9e-39) 1/scale is inf in
fp32, and the scaled gradients of a finite forward pass have underflowed to exactly 0 (a denormal scale underflows or keeps a denormal): the test passes, then
0 * inf = NaN (denormal * inf = inf). The step is not skipped. A training loop whose scale halves on every skipped step reaches this after about 140 steps.
"""
import sys

import torch

dev = sys.argv[1] if len(sys.argv) > 1 else "cpu"
print("torch", torch.__version__, "device", dev)
print(f"{'scale':>8} {'found_inf':>9} {'grads finite after unscale_':>28} {'step applied':>13} {'params finite':>14}")
for scale in (65536.0, 1.0, 1e-30, 1e-38, 1e-40, 1e-45, 0.0):
    torch.manual_seed(0)
    model = torch.nn.Linear(8, 8).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(dev, init_scale=scale)
    loss = model(torch.randn(16, 8, device=dev)).pow(2).mean()          # a finite loss: nothing overflows anywhere
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    found = sum(float(v.item()) for v in scaler._per_optimizer_states[id(opt)]["found_inf_per_device"].values())
    grads_ok = all(torch.isfinite(p.grad).all().item() for p in model.parameters())
    scaler.step(opt)                                                      # skipped only if found_inf > 0
    applied = bool(opt.state) and float(next(iter(opt.state.values()))["step"]) > 0
    params_ok = all(torch.isfinite(p).all().item() for p in model.parameters())
    print(f"{scale:>8.0e} {found:>9.0f} {str(grads_ok):>28} {str(applied):>13} {str(params_ok):>14}")
