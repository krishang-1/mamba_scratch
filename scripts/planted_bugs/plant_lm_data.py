"""Plants one bug at a time in encode_stream / lm_batch (scratch copy) and checks the new tests in tests/test_data.py fail.
    .venv\\Scripts\\python.exe scripts\\planted_bugs\\plant_lm_data.py"""
import shutil, subprocess, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
F = "mamba/data.py"
# Discarded as equivalent: using the "train" rng stream for eval windows (the windows come from a different array, so no property depends on the random numbers).
MUTANTS = [
    ("eos id wrong", 'eos = tok.token_to_id("<eos>")', 'eos = tok.token_to_id("<unk>")'),
    ("last partial batch dropped", "    if buf:\n        out += [", "    if False:\n        out += ["),
    ("stories reordered", "    out, buf = [], []\n", "    out, buf = [], []\n    texts = sorted(texts)\n"),
    ("train/val streams swapped", 'ids = train_ids if split == "train" else val_ids', 'ids = val_ids if split == "train" else train_ids'),
    ("window start range one short", "integers(0, len(ids) - seq_len, size=batch)\n    win = np.stack([ids[s:s + seq_len + 1] for s in starts])\n    return torch.from_numpy(win[:, :-1].copy()), torch.from_numpy(win[:, 1:].copy())\n\n\ndef tinystories",
     "integers(0, len(ids) - seq_len - 1, size=batch)\n    win = np.stack([ids[s:s + seq_len + 1] for s in starts])\n    return torch.from_numpy(win[:, :-1].copy()), torch.from_numpy(win[:, 1:].copy())\n\n\ndef tinystories"),
    ("window start range one long", "integers(0, len(ids) - seq_len, size=batch)\n    win = np.stack([ids[s:s + seq_len + 1] for s in starts])\n    return torch.from_numpy(win[:, :-1].copy()), torch.from_numpy(win[:, 1:].copy())\n\n\ndef tinystories",
     "integers(0, len(ids) - seq_len + 1, size=batch)\n    win = np.stack([ids[s:s + seq_len + 1] for s in starts])\n    return torch.from_numpy(win[:, :-1].copy()), torch.from_numpy(win[:, 1:].copy())\n\n\ndef tinystories"),
    ("targets not shifted", "    return torch.from_numpy(win[:, :-1].copy()), torch.from_numpy(win[:, 1:].copy())\n\n\ndef tinystories", "    return torch.from_numpy(win[:, :-1].copy()), torch.from_numpy(win[:, :-1].copy())\n\n\ndef tinystories"),
    ("too-short stream accepted", "    if len(ids) < seq_len + 1:\n        raise ValueError(f\"{split} stream", "    if len(ids) < 0:\n        raise ValueError(f\"{split} stream"),
]
survivors = 0
for what, old, new in MUTANTS:
    with tempfile.TemporaryDirectory() as tmp:
        for d in ("mamba", "tests"):
            shutil.copytree(ROOT / d, Path(tmp) / d, ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copy(ROOT / "pyproject.toml", tmp)
        f = Path(tmp) / F
        text = f.read_bytes().decode().replace("\r\n", "\n")
        if text.count(old) != 1:
            print(f"SKIP {what}: pattern found {text.count(old)} times"); survivors += 1; continue
        f.write_bytes(text.replace(old, new).encode())
        r = subprocess.run([sys.executable, "-m", "pytest", "tests/test_data.py", "-q", "-x", "-k", "encode_stream or lm_batch"], cwd=tmp, capture_output=True, text=True)
        survivors += r.returncode == 0
        print("caught  " if r.returncode else "SURVIVED", what)
print("survivors:", survivors, "of", len(MUTANTS))
