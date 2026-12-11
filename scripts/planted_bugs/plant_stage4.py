"""Plant bugs one at a time in Stage 4 code; run the relevant tests in a scratch copy. (file, name, old, new, tests)"""
import shutil, subprocess, sys, pathlib, tempfile
ROOT = pathlib.Path(sys.argv[1]); PY = sys.argv[2]
T = "tests/test_baseline.py"; D = "tests/test_data.py"; TR = "tests/test_train.py"; AB = "tests/test_ablations.py"; ST = "tests/test_stats.py"
BUGS = [
 ("mamba/baseline.py", "rope: rotate wrong direction", "x1 * sin + x2 * cos], dim=-1)", "x1 * sin - x2 * cos], dim=-1)", T),
 ("mamba/baseline.py", "rope: base frequency exponent", "-torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / head_dim", "-torch.arange(0, head_dim, 2, dtype=torch.float32, device=positions.device) / (head_dim + 2)", T),
 ("mamba/baseline.py", "attention not causal", "F.scaled_dot_product_attention(q, k, v, is_causal=True)", "F.scaled_dot_product_attention(q, k, v, is_causal=False)", T),
 ("mamba/baseline.py", "cache attends over stale slot", "cache.k[:, :, :n + 1], cache.v[:, :, :n + 1])", "cache.k[:, :, :n], cache.v[:, :, :n + 1])", T),
 ("mamba/baseline.py", "swiglu gate dropped", "self.w2(F.silu(self.w1(x)) * self.w3(x))", "self.w2(F.silu(self.w1(x)))", T),
 ("mamba/baseline.py", "no residual in mlp", "return x + self.mlp(self.n2(x))\n\n    def step", "return self.mlp(self.n2(x))\n\n    def step", T),
 ("mamba/baseline.py", "head untied", "return F.linear(self.norm(x), self.embed.weight)", "return F.linear(self.norm(x), self.embed.weight.detach().clone())", T),
 ("mamba/baseline.py", "param matcher off", "f = round((target - fixed) / (3 * d * n_layer) / 8) * 8", "f = round((target - fixed) / (3 * d * n_layer) / 8) * 8 + 64", T),
 ("mamba/data.py", "selective copy: targets unsorted", "pos = np.sort(rng.choice(body, size=M, replace=False))", "pos = rng.choice(body, size=M, replace=False)", D),
 ("mamba/data.py", "induction: query uses wrong successor", "y[i, L - 1] = x[i, p + 1]", "y[i, L - 1] = x[i, p]", D),
 ("mamba/data.py", "induction: special not unique", "x = rng.integers(0, special, size=(batch, L)).astype(np.int64)", "x = rng.integers(0, special + 1, size=(batch, L)).astype(np.int64)", D),
 ("mamba/data.py", "split id dropped from seed", "np.random.SeedSequence([seed, SPLITS[split], index])", "np.random.SeedSequence([seed, 0, index])", D),
 ("mamba/data.py", "mqar: duplicate keys", "keys = rng.choice(task.n_keys, size=P, replace=False)", "keys = rng.choice(task.n_keys, size=P, replace=True)", D),
 ("mamba/data.py", "text: eval window from train part", "lo, hi = (0, n_train) if split == \"train\" else (n_train, len(ids))", "lo, hi = (0, n_train) if split == \"train\" else (0, len(ids))", D),
 ("mamba/data.py", "text: targets not shifted", "win[:, 1:].copy()", "win[:, :-1].copy()", D),
 ("mamba/train.py", "decay applied to A_log", "NO_DECAY_NAMES = (\"A_log\", \"D\")", "NO_DECAY_NAMES = (\"D\",)", TR),
 ("mamba/train.py", "decay applied to 1-D params", "(no_decay if p.ndim < 2 or leaf in NO_DECAY_NAMES else decay)", "(no_decay if leaf in NO_DECAY_NAMES else decay)", TR),
 ("mamba/train.py", "no warmup", "if step < cfg.warmup_steps:\n        return cfg.lr * (step + 1) / cfg.warmup_steps", "if False:\n        return cfg.lr * (step + 1) / cfg.warmup_steps", TR),
 ("mamba/train.py", "cosine to zero", "cfg.lr * (cfg.min_lr_frac + (1 - cfg.min_lr_frac) * 0.5", "cfg.lr * (0.0 + (1 - cfg.min_lr_frac) * 0.5", TR),
 ("mamba/train.py", "optimizer state not restored", "    opt.load_state_dict(ck[\"opt\"])\n", "", TR),
 ("mamba/train.py", "step not restored", "    return ck[\"step\"]", "    return 0", TR),
 ("mamba/train.py", "rng not restored", "    set_rng_state(ck[\"rng\"])\n", "", None),
 ("mamba/train.py", "grad clip skipped", "gnorm = nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)", "gnorm = nn.utils.clip_grad_norm_(model.parameters(), 1e9)", TR),
 ("mamba/train.py", "ignore index not used", "ignore_index=IGNORE)\n\n\ndef rng_state", "ignore_index=-1)\n\n\ndef rng_state", TR),
 ("mamba/eval.py", "seq_acc: any instead of all", "((right | ~mask).all(1))", "((right | ~mask).any(1))", TR),
 ("mamba/ssm.py", "fixed delta still selective", "pre = self.dt_bias.to(dtype).expand(*x.shape[:-1], -1)", "pre = self.dt_bias.to(dtype) + x.mean(-1, keepdim=True)", AB),
 ("mamba/ssm.py", "fixed B ignores parameter", "B = next(parts) if self.sel_B else self.B_fixed.expand(*x.shape[:-1], -1)", "B = next(parts) if self.sel_B else torch.ones_like(self.B_fixed).expand(*x.shape[:-1], -1)", AB),
 ("mamba/block.py", "conv switch ignored", "if cfg.use_conv else None", "if True else None", AB),
 ("scripts/stats.py", "t critical value wrong", "return T95[df - 1] if df <= 30", "return T95[df] if df <= 30", ST),
 ("scripts/stats.py", "paired uses unshared seeds", "seeds = sorted(set(a) & set(b))", "seeds = sorted(set(a) | set(b))", ST),
 ("scripts/stats.py", "verdict ignores interval", "return \"not resolved (interval includes 0)\" if abs(mean) <= half", "return \"not resolved (interval includes 0)\" if abs(mean) <= 0", ST),
]
EQUIVALENT = [
 "baseline.py cache position shifted by +1: RoPE depends only on relative position, so a constant shift changes nothing",
 "eval.py accuracy counting non-target positions: those have y = -100, which no argmax equals, so the count is unchanged",
]
tmp = pathlib.Path(tempfile.mkdtemp()); surv = []
for f, name, old, new, tests in BUGS:
    work = tmp / "w"
    if work.exists(): shutil.rmtree(work)
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle"))
    p = work / f; src = p.read_text()
    if src.count(old) != 1:
        print(f"!! {name}: pattern matches {src.count(old)}"); surv.append(name + " (bad pattern)"); continue
    p.write_text(src.replace(old, new))
    cmd = [PY, "-m", "pytest", "-x", "-q", "-p", "no:cacheprovider"] + ([tests] if tests else ["tests"])
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True)
    print(("caught   " if r.returncode else "SURVIVED ") + name, flush=True)
    if not r.returncode: surv.append(name)
print(f"\n{len(EQUIVALENT)} equivalent mutants discarded (listed in file)")
print(f"planted {len(BUGS)}, survivors {len(surv)}: {surv}")
