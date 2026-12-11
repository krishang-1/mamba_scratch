"""Applies the decision rules of EXPERIMENTS.md Amendments 1 and 2 to the saved summaries of Job G, exactly as written there.

    .venv\\Scripts\\python.exe scripts\\apply_amendment_rules.py runs\\kaggle_g\\amend2
"""
import json
import pathlib
import sys

root = pathlib.Path(sys.argv[1])
S = {n: json.loads((root / n / "summary.json").read_text()) for n in ("e1_tf_lr2e-4", "e1_tf_lr1e-3", "e2b_pilot")}
print("run               steps  lr     eval_seqs  loss    token_acc  seq_acc  script_s")
for n, s in S.items():
    print(f"{n:17s} {s['steps']:6d} {s['lr']:<6g} {s['eval_sequences']:9d}  {s['loss']:.3f}  {s['token_acc']:.3f}      {s['seq_acc']:.3f}    {s['script_seconds']}")
tf = [S["e1_tf_lr2e-4"], S["e1_tf_lr1e-3"]]
best = max(tf, key=lambda s: (s["token_acc"], -s["loss"]))
print("\nAmendment 1/2, E1 transformer precondition: pass if some lr has final eval token accuracy > 0.15 (1000 sequences; chance 0.067)")
if best["token_acc"] > 0.15:
    print(f"  -> PASSED by lr {best['lr']:g} ({best['token_acc']:.3f}). E1 real runs use batch 8 and 50,000 steps as configured there.")
else:
    print(f"  -> FAILED: best lr {best['lr']:g} reached {best['token_acc']:.3f}. Fallback (Amendment 2b): one transformer seed 1, batch 64, 50,000 steps, lr {best['lr']:g}; cost 0.14 GPU-h.")
p = S["e2b_pilot"]
print("\nAmendment 1, E2b pilot: if final eval token accuracy <= 0.10 (chance 0.071), E2b is not run further; if > 0.10 the six runs go ahead after approval")
if p["token_acc"] <= 0.10:
    print(f"  -> {p['token_acc']:.3f} <= 0.10: E2b is NOT run at this budget; reported as 'Mamba did not leave chance on L=4096 Selective Copying in 20K steps at batch 16'.")
else:
    print(f"  -> {p['token_acc']:.3f} > 0.10: the six E2b runs may go ahead (about 2.3 GPU-h): needs approval, not started.")
