"""CPU diagnosis of the Kaggle Job D selective-copy smoke run (fp32, scan=fast; amp has no effect on CPU).
Usage: .venv\Scripts\python.exe scripts\diagnose_smoke_copy.py SEQ_LEN STEPS mamba|transformer OUT_DIR
Prints one JSON line with the final eval metrics. Same model, task, seeds and optimiser settings as kaggle/job_d.py."""
import json, sys, time, torch
sys.path.insert(0, '.')
from mamba import MambaConfig, MambaLM, RunConfig
from mamba.baseline import TransformerLM, match_to_mamba
from mamba.config import TrainConfig
from mamba.data import SelectiveCopyTask, selective_copy_batch
from mamba.train import train
L, steps, which = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
task = SelectiveCopyTask(seq_len=L, vocab=8, n_memorize=4)
mcfg = MambaConfig(d_model=32, n_layer=2, vocab_size=8, d_state=8, scan='fast')
torch.manual_seed(0)
model = MambaLM(mcfg) if which == 'mamba' else TransformerLM(match_to_mamba(mcfg, 32, 2, 2, tol=0.1))
cfg = TrainConfig(steps=steps, batch_size=32, lr=3e-3, warmup_steps=20, log_every=50, eval_every=100, eval_batches=8, ckpt_every=10**9, amp=False)
t=time.time()
res = train(model, lambda s, i: selective_copy_batch(task, 32, 0, s, i), cfg, RunConfig(name=f'diag_{which}_L{L}_s{steps}', out_dir=sys.argv[4]), device='cpu')
print(json.dumps({'L':L,'steps':steps,'model':which,'res':res,'sec':round(time.time()-t)}))
