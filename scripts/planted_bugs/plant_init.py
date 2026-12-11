"""Plants one init bug at a time in a scratch copy and checks that test_default_initialisation_keeps_the_original_random_draw_order fails.
Usage: .venv\\Scripts\\python.exe scripts\\planted_bugs\\plant_init.py"""
import shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MUTANTS = [
    ("mamba/model.py", "nn.init.normal_(self.embed.weight, std=0.02)", "nn.init.normal_(self.embed.weight, std=0.021)", "embedding std"),
    ("mamba/model.py", "layer.mixer.out_proj.weight /= math.sqrt(cfg.n_layer)", "layer.mixer.out_proj.weight /= math.sqrt(cfg.n_layer + 1)", "residual scaling"),
    ("mamba/model.py", "        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)\n\n        nn.init.normal_",
     "        self.norm = RMSNorm(cfg.d_model, cfg.norm_eps)\n        torch.rand(1)\n        nn.init.normal_", "extra draw before the embedding re-init"),
    ("mamba/block.py", "        self.in_proj = nn.Linear(cfg.d_model, 2 * d, bias=False)\n", "        self.in_proj = nn.Linear(cfg.d_model, 2 * d, bias=False)\n        torch.rand(1)\n", "extra draw after in_proj"),
    ("mamba/ssm.py", "self.D = nn.Parameter(torch.ones(d))", "self.D = nn.Parameter(torch.ones(d) * 1.001)", "D init"),
    ("mamba/ssm.py", "self.A_log = nn.Parameter(torch.log(n).repeat(d, 1))", "self.A_log = nn.Parameter(torch.log(n + 1e-3).repeat(d, 1))", "A init"),
    ("mamba/ssm.py", "self.dt_proj.weight.uniform_(-std, std)", "self.dt_proj.weight.uniform_(-std * 1.01, std * 1.01)", "dt_proj weight range"),
    ("mamba/ssm.py", "copy_(inverse_softplus(dt))", "copy_(inverse_softplus(dt * 1.001))", "dt bias"),
    ("mamba/block.py", "self.conv1d = nn.Conv1d(d, d, cfg.d_conv, groups=d, bias=True)", "self.conv1d = nn.Conv1d(d, d, cfg.d_conv, groups=d, bias=False)", "conv bias dropped"),
]
TEST = "tests/test_ablations.py::test_default_initialisation_keeps_the_original_random_draw_order"
survivors = 0
for path, old, new, what in MUTANTS:
    with tempfile.TemporaryDirectory() as tmp:
        for d in ("mamba", "tests"):
            shutil.copytree(ROOT / d, Path(tmp) / d, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "pyproject.toml", tmp)
        f = Path(tmp) / path
        text = f.read_bytes().decode().replace("\r\n", "\n")
        if text.count(old) != 1:
            print(f"SKIP {what}: pattern found {text.count(old)} times"); survivors += 1; continue
        f.write_bytes(text.replace(old, new).encode())
        r = subprocess.run([sys.executable, "-m", "pytest", TEST, "-q", "-x"], cwd=tmp, capture_output=True, text=True)
        caught = r.returncode != 0
        survivors += not caught
        print(("caught  " if caught else "SURVIVED"), what)
print("survivors:", survivors, "of", len(MUTANTS))
