"""Plant bugs in the Amendment 20 code (analysis, runner, MQARVariantTask) one at a time in scratch copies; run its tests on each (4 in parallel).

    .venv\\Scripts\\python.exe scripts\\planted_bugs\\plant_mqar_ablation.py . .venv\\Scripts\\python.exe
"""
import concurrent.futures, pathlib, shutil, subprocess, sys, tempfile

ROOT = pathlib.Path(sys.argv[1]).resolve(); PY = str(pathlib.Path(sys.argv[2]).resolve())
A, M, D = "scripts/analyze_mqar_ablation.py", "scripts/mqar_ablation.py", "mamba/data.py"
BUGS = [
 (A, "learned threshold exclusive", 'by[(c, s)]["token_acc"] >= LEARNED', 'by[(c, s)]["token_acc"] > LEARNED'),
 (A, "sufficient in any seed", '"sufficient": bool(gap) and all(learned(on, s) for s in gap)', '"sufficient": bool(gap) and any(learned(on, s) for s in gap)'),
 (A, "necessary read from the wrong cell", 'all(not learned(off, s) for s in gap)', 'all(not learned(on, s) for s in gap)'),
 (A, "gap ignores our corner", "if not learned(ours, s) and learned(zoo, s)]", "if learned(zoo, s)]"),
 (A, "main effect sign", 'diffs.append(by[(tuple(hi), s)]["token_acc"] - by[(tuple(lo), s)]["token_acc"])', 'diffs.append(by[(tuple(lo), s)]["token_acc"] - by[(tuple(hi), s)]["token_acc"])'),
 (A, "incomplete seeds counted", "complete = [s for s in seeds if all((c, s) in by for c in itertools.product([False, True], repeat=3))]", "complete = seeds"),
 (A, "no-gap guard dropped", '"sufficient": bool(gap) and all(', '"sufficient": all('),
 (M, "switches swapped in the runner", "all_queried=c[0], echo_value=c[1], power_law=c[2])", "all_queried=c[1], echo_value=c[0], power_law=c[2])"),
 (M, "weight decay off", "lr=1e-3, weight_decay=0.1,", "lr=1e-3, weight_decay=0.0,"),
 (D, "variant: half queried takes 1", "Q = P if task.all_queried else P // 2", "Q = P if task.all_queried else 1"),
 (D, "variant: no echo", "        if task.echo_value:\n            x[i, pos + 1] = vals[q]\n", ""),
 (D, "variant: power law ignored", "w = (np.arange(1, slots + 1) / slots) ** (task.power_a - 1) if task.power_law else np.ones(slots)", "w = np.ones(slots)"),
 (D, "variant: grid draw order swapped", "            pos = 2 * P + 2 * np.sort(rng.choice(slots, size=Q, replace=False, p=w))\n            q = rng.permutation(P) if task.all_queried else rng.choice(P, size=Q, replace=False)\n",
  "            q = rng.permutation(P) if task.all_queried else rng.choice(P, size=Q, replace=False)\n            pos = 2 * P + 2 * np.sort(rng.choice(slots, size=Q, replace=False, p=w))\n"),
 (D, "variant: target is the key", "        y[i, pos] = vals[q]\n    return torch.from_numpy(x), torch.from_numpy(y)\n\n\ndef selective_copy_batch", "        y[i, pos] = keys[q]\n    return torch.from_numpy(x), torch.from_numpy(y)\n\n\ndef selective_copy_batch"),
 (D, "variant: grid only with echo", "grid = task.echo_value or task.power_law", "grid = task.echo_value"),
]
TESTS = ["tests/test_analyze_mqar_ablation.py", "tests/test_mqar_variant.py"]


def one(i, f, name, old, new, tmp):
    work = tmp / f"w{i}"
    shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", ".venv", ".git", "notes", "runs", "kaggle", "data", "results"))
    p = work / f
    src = p.read_text()
    if src.count(old) != 1:
        return name, f"bad pattern ({src.count(old)} matches)"
    p.write_text(src.replace(old, new))
    r = subprocess.run([PY, "-m", "pytest", *TESTS, "-x", "-q", "-p", "no:cacheprovider"], cwd=work, capture_output=True, text=True)
    shutil.rmtree(work, ignore_errors=True)
    return name, "caught" if r.returncode else "SURVIVED"


if __name__ == "__main__":
    tmp = pathlib.Path(tempfile.mkdtemp())
    with concurrent.futures.ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda a: one(a[0], *a[1], tmp), enumerate(BUGS)))
    for name, verdict in res:
        print(f"{verdict:10s} {name}")
    bad = [n for n, v in res if v != "caught"]
    print(f"\nplanted {len(BUGS)}, caught {len(BUGS) - len(bad)}, not caught {len(bad)}: {bad}")
