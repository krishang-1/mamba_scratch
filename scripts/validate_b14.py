"""B14 fix check on the saved failing step: the weights and batch of step 5,165 of the E1 Mamba lr 1e-3 seed 1 re-run (event_forward_05165.pt from diagnose_fp16.py).

    .venv\\Scripts\\python.exe scripts\\validate_b14.py EVENT.pt OUT.json [--device cuda]

Runs the same weights on the same batch four ways (old and fixed mixer, fp32 and fp16 autocast), with the kernel scan on cuda. Expected: only (old, fp16) is
non-finite; (fixed, fp16) agrees with fp32; with the loss scale of that step, all parameter gradients of (fixed, fp16) are finite.
"""
import argparse
import json
import pathlib
import sys

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from diagnose_fp16 import legacy_mixer_forward
from mamba import MambaConfig, MambaLM
from mamba.block import MambaMixer
from mamba.train import loss_fn

ap = argparse.ArgumentParser()
ap.add_argument("event")
ap.add_argument("out")
ap.add_argument("--device", default="cuda")
a = ap.parse_args()
ev = torch.load(a.event, map_location="cpu", weights_only=False)
dev = a.device
model = MambaLM(MambaConfig(d_model=64, n_layer=2, vocab_size=16, scan="kernel" if dev == "cuda" else "fast")).to(dev)
model.load_state_dict(ev["model"])
x, y = ev["x"].to(dev).long(), ev["y"].to(dev).long()      # the slim copy stores them as int16
fixed = MambaMixer.forward
res, ref_logits = {}, None
for name, fwd, amp in (("old_fp32", legacy_mixer_forward, False), ("old_fp16", legacy_mixer_forward, True), ("fixed_fp32", fixed, False), ("fixed_fp16", fixed, True)):
    MambaMixer.forward = fwd
    model.zero_grad()
    with torch.autocast(dev, dtype=torch.float16, enabled=amp):
        logits = model(x)
    loss = loss_fn(logits, y)
    (loss * ev["scale"]).backward()
    lg = logits.detach().float()
    r = {"logits_nonfinite": int((~torch.isfinite(lg)).sum()), "loss": float(loss), "grads_nonfinite_params": [n for n, p in model.named_parameters() if not torch.isfinite(p.grad).all()]}
    if name == "old_fp32":
        ref_logits = lg
    elif r["logits_nonfinite"] == 0:
        r["rel_logit_error_vs_fp32"] = float((lg - ref_logits).norm() / ref_logits.norm())
        r["argmax_agreement_vs_fp32"] = float((lg.argmax(-1) == ref_logits.argmax(-1)).float().mean())
    res[name] = r
MambaMixer.forward = fixed
res["step"], res["loss_scale_of_that_step"] = ev["step"], ev["scale"]
pathlib.Path(a.out).write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))
