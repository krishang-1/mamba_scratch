"""Job plant23: the planted-bug check of the Amendment 23 code (scripts/planted_bugs/plant_a23.py, 28 mutants) on a CPU-only Kaggle session,
so the laptop runs no heavy tests. Each mutant is planted in its own scratch copy of the embedded code, never in the repository.

Results: /kaggle/working/plant_a23.json (per mutant: caught, caught by a hang, or survived) and /kaggle/working/plant_a23.log.
"""
import base64, io, json, os, platform, subprocess, sys, time, zipfile

T0 = time.time()
WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.getcwd()
REPO = os.path.join(WORK, "repo")
zipfile.ZipFile(io.BytesIO(base64.b64decode(PAYLOAD))).extractall(REPO)
rec = os.path.join(WORK, "plant_a23.json")
with open(os.path.join(WORK, "plant_a23.log"), "w") as log:
    log.write(f"commit {globals().get('COMMIT')} dirty {globals().get('DIRTY')} python {platform.python_version()} cpus {os.cpu_count()}\n")
    log.flush()
    rc = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "planted_bugs", "plant_a23.py"), REPO, sys.executable, rec],
                        cwd=REPO, stdout=log, stderr=subprocess.STDOUT).returncode
    log.write(f"returncode {rc} session_seconds {time.time() - T0:.1f}\n")
r = json.load(open(rec)) if os.path.exists(rec) else {}
r.update({"commit": globals().get("COMMIT"), "dirty": globals().get("DIRTY"), "returncode": rc, "session_seconds": round(time.time() - T0, 1)})
json.dump(r, open(rec, "w"), indent=1)
print(open(os.path.join(WORK, "plant_a23.log")).read()[-3000:])
