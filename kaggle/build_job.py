"""Bundle mamba/, tests/ and an entry script into one private Kaggle kernel folder.

A push uploads a single code file, so the package is embedded as base64 zip in that file.

    .venv\\Scripts\\python.exe kaggle\\build_job.py a
"""
import base64, io, json, pathlib, subprocess, sys, zipfile

ROOT = pathlib.Path(__file__).resolve().parent.parent
USER = "krishangraju"           # kaggle username, used only to form the kernel id
# Amendment 23: each session's -t, set from the quota left before its push (operational; the total cap of 7.0 h is the driver's budget rule).
# Sessions before the 00:00 UTC reset also stop at 23:30 UTC.
A23_T = {1: 11000, 2: 32400, 3: 21600, 4: 21600}
A23_DEADLINE = {1: "2026-12-25T23:30:00", 2: None, 3: None, 4: None}
JOBS = {"a": ("job_a.py", "mamba-scratch-job-a", 15 * 60 + 300),
        "b": ("job_b.py", "mamba-scratch-job-b", 25 * 60 + 300),
        "d": ("job_d.py", "mamba-scratch-job-d", 25 * 60 + 300),
        "e": ("job_e.py", "mamba-scratch-job-e", 15 * 60 + 300),
        "f": ("job_f.py", "mamba-scratch-job-f", 35 * 60 + 300),
        "g": ("job_g.py", "mamba-scratch-job-g", 50 * 60 + 300),
        "h": ("job_h.py", "mamba-scratch-job-h", 30 * 60 + 300),
        "i": ("job_i.py", "mamba-scratch-job-i", 4 * 3600 + 1800),
        "b14": ("job_b14.py", "mamba-scratch-job-b14", 30 * 60 + 300),
        "b14b": ("job_b14b.py", "mamba-scratch-job-b14b", 20 * 60 + 300),
        "j": ("job_j.py", "mamba-scratch-job-j", 2 * 3600 + 1800),
        "e5": ("job_e5.py", "mamba-scratch-job-e5", 2 * 3600),
        "k": ("job_k.py", "mamba-scratch-job-k", 3 * 3600 + 1800),
        "e5p": ("job_e5p.py", "mamba-scratch-job-e5p", 30 * 60),
        "e5q": ("job_e5p.py", "mamba-scratch-job-e5q", 30 * 60),
        "e5r": ("job_e5p.py", "mamba-scratch-job-e5r", 30 * 60),
        "l": ("job_e3.py", "mamba-scratch-job-l", 90 * 60),
        "m": ("job_e3.py", "mamba-scratch-job-m", 4 * 3600 + 1800),
        "len": ("job_len.py", "mamba-scratch-job-len", 45 * 60),
        "n": ("job_e3.py", "mamba-scratch-job-n", 60 * 60),
        "o": ("job_e3.py", "mamba-scratch-job-o", 2 * 3600),
        "p": ("job_kt.py", "mamba-scratch-job-p", 30 * 60),
        "q": ("job_e3.py", "mamba-scratch-job-q", 3 * 3600),
        "r": ("job_e3.py", "mamba-scratch-job-r", 2 * 3600),
        "s": ("job_e3.py", "mamba-scratch-job-s", 3600),
        "c": ("job_c.py", "mamba-scratch-job-c", 30 * 60 + 600),
        "a19": ("job_a19.py", "mamba-scratch-job-a19", 9000),         # Amendment 21a: the driver's cap is 8,700 s of wall-clock
        "a22": ("job_a22.py", "mamba-scratch-job-a22", 9300),         # Amendment 22d: the driver's cap is 9,000 s of wall-clock
        "abl0": ("job_abl.py", "mamba-scratch-job-abl0", 12 * 3600),  # Amendment 21b, CPU only
        "abl1": ("job_abl.py", "mamba-scratch-job-abl1", 12 * 3600),
        "ssd": ("job_ssd.py", "mamba-scratch-job-ssd", 5400),          # SSD kernel tests, planted bugs, benchmark; the user's 1.5 GPU-h (2026-12-25)
        "ssd2": ("job_ssd.py", "mamba-scratch-job-ssd2", 1800),        # PART "rerun" of named tests (SELECT is set in PREFIX before a rerun)
        "ssdb": ("job_ssd.py", "mamba-scratch-job-ssdb", 1200),        # PART "bench": a repeat of the benchmark only (block 5, 2026-12-25)
        "pa23": ("job_pa23.py", "mamba-scratch-job-pa23", 1800),        # probes before Amendment 23 (the user's goal of 2026-12-25 night, block 1)
        "pa23cpu": ("job_pa23.py", "mamba-scratch-job-pa23cpu", 3600),  # the same with --dry cpu, CPU only
        "suite": ("job_suite.py", "mamba-scratch-job-suite", 3600),     # CPU only: fresh clone of main, full CPU suite (2026-12-25 night, block 5)
        "abl2": ("job_abl.py", "mamba-scratch-job-abl2", 12 * 3600),  # Amendment 25: seed 2, CPU only
        "abl3": ("job_abl.py", "mamba-scratch-job-abl3", 12 * 3600),  # Amendment 25: seed 3, CPU only
        "abl4": ("job_abl.py", "mamba-scratch-job-abl4", 12 * 3600),  # Amendment 25: seed 4, CPU only
        "abl5": ("job_abl.py", "mamba-scratch-job-abl5", 12 * 3600),  # Amendment 25: seed 5, CPU only
        "abl6": ("job_abl.py", "mamba-scratch-job-abl6", 12 * 3600),  # Amendment 25: seed 6, CPU only
        "abl7": ("job_abl.py", "mamba-scratch-job-abl7", 12 * 3600),  # Amendment 25: seed 7, CPU only
        "ssdt": ("job_ssdt.py", "mamba-scratch-job-ssdt", 2520),
        "plant23": ("job_plant23.py", "mamba-scratch-job-plant23", 10800),  # CPU only: the A23 planted-bug check (closing session, block 2)       # Amendment 24: SSD tile sweep, cap 0.7 GPU-h
        **{f"a23s{i}": ("job_a23.py", f"mamba-scratch-job-a23s{i}", A23_T[i]) for i in A23_T}}       # Amendment 23 sessions (operational: -t set before each push)
CPU_ONLY = {"abl0", "abl1", "pa23cpu", "suite", "plant23"} | {f"abl{k}" for k in range(2, 8)}
INTERNET = {"suite"}                                                 # the suite job clones the public repository                                         # pushed without --accelerator; enable_gpu false

# data files embedded in a job's payload (not code, so not under mamba/, tests/ or scripts/): arcname -> path relative to the repo root
EXTRA = {"b14b": {"b14_inputs/event_forward_05165.pt": "runs/kaggle_b14/b14/kernel/event_forward_05165_slim.pt"}}   # int16 copy of the batch: a Kaggle push rejects large scripts
PREFIX = {"l": 'PART = "arm"\n', "m": 'PART = "grid"\n', "n": 'PART = "mqar"\n', "o": 'PART = "c9"\n', "q": 'PART = "e1x3"\n', "r": 'PART = "zmqar"\n', "s": 'PART = "zmqar2"\n', "abl0": "SEEDS = [0]\n", "abl1": "SEEDS = [1]\n", **{f"abl{k}": f"SEEDS = [{k}]\n" for k in range(2, 8)}, "pa23cpu": 'DRY = "cpu"\n', "ssd2": 'PART = "rerun"\nSELECT = []\n', "ssdb": 'PART = "bench"\nSELECT = []\n', "e5q": 'LRS_DEFAULT = "1e-2,3e-2"\n',
          **{f"a23s{i}": f"SESSION = {i}\nSESSION_CAP_S = {A23_T[i] - 300}\nDEADLINE_UTC = {A23_DEADLINE[i]!r}\n" for i in (1, 2, 3, 4)}, "e5q": 'LRS_DEFAULT = "1e-2,3e-2"\n',
          "e5r": 'RUNS_DEFAULT = "mamba:5e-3,mamba:2e-2,transformer:2e-3,transformer:5e-3"\nCAP_S = 720\n'}      # Amendment 12: each model its own two points; cap 0.2 GPU-h       # job_e3.py runs one of two parts, chosen by the line prepended here
KERNEL_SOURCES = {"len": ["krishangraju/mamba-scratch-job-m"], **{f"a23s{i}": [f"krishangraju/mamba-scratch-job-a23s{i - 1}"] for i in (2, 3, 4)}}        # the checkpoints of Job M are that kernel's output; a kernel source mounts it under /kaggle/input/
DATASETS = {"e5": ["krishangraju/tinystories-bpe4096-100m"], "e5p": ["krishangraju/tinystories-bpe4096-100m"], "e5q": ["krishangraju/tinystories-bpe4096-100m"],
            "e5r": ["krishangraju/tinystories-bpe4096-100m"]}        # private dataset made by scripts/prepare_tinystories.py


def build(job: str) -> pathlib.Path:
    entry, slug, timeout = JOBS[job]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for folder in ("mamba", "tests", "scripts"):
            for p in sorted((ROOT / folder).rglob("*.py")):
                z.write(p, p.relative_to(ROOT).as_posix())
        for name in ("pyproject.toml", "kaggle/kernel_mutants.py"):
            z.write(ROOT / name, name)
        for arc, path in EXTRA.get(job, {}).items():
            z.write(ROOT / path, arc)
    out = ROOT / "kaggle" / "jobs" / job
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "mamba", "tests", "scripts", "kaggle"], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    code = f'COMMIT = "{commit}"\nDIRTY = {dirty}\n' + PREFIX.get(job, "") + (ROOT / "kaggle" / entry).read_text()
    (out / "script.py").write_text(f'PAYLOAD = "{base64.b64encode(buf.getvalue()).decode()}"\n{code}')
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{USER}/{slug}", "title": slug, "code_file": "script.py", "language": "python",
        "kernel_type": "script", "is_private": True, "enable_gpu": job not in CPU_ONLY, "enable_internet": job in INTERNET,
        "dataset_sources": DATASETS.get(job, []), "competition_sources": [], "kernel_sources": KERNEL_SOURCES.get(job, [])}, indent=1))
    return out


if __name__ == "__main__":
    job = sys.argv[1] if len(sys.argv) > 1 else "a"
    out = build(job)
    entry, slug, timeout = JOBS[job]
    k = f"{USER}/{slug}"
    print(f"Built {out}\n\nRun in cmd.exe from the repo root:\n"
          f"  .venv\\Scripts\\kaggle.exe kernels push -p {out.relative_to(ROOT)}{'' if job in CPU_ONLY else ' --accelerator NvidiaTeslaT4'} -t {timeout}\n"
          f"  .venv\\Scripts\\kaggle.exe kernels status {k}\n"
          f"  .venv\\Scripts\\kaggle.exe kernels output {k} -p runs\\kaggle_{job}")
