"""Amendment 4: C1 and C2 for the repeated Mamba runs (Job J), with the health gate of rule 4a, and the tables with per-run health and fp16 headroom.

    .venv\\Scripts\\python.exe scripts\\analyze_rerun.py RERUN_RUNS_DIR JOB_I_RUNS_DIR JOB_I_HEALTH.json OUT_PREFIX

RERUN_RUNS_DIR: the new Mamba runs (summary.json, lengths.json, metrics.jsonl and ckpt.pt per run). JOB_I_RUNS_DIR and JOB_I_HEALTH.json: the Job I runs; only its
TRANSFORMER runs are used (Amendment 4b); its Mamba runs are shown apart, as pre-fix observations, never pooled. Writes OUT_PREFIX.json and OUT_PREFIX.md.

Rule 4a: C1 (E1) and C2 (E2a) are applied to a cell only if all 3 of its seeds are numerically healthy (non-finite parameters or loss scale below 1 = failed).
Otherwise the outcome is "not assessable: numerical failure in k of 3 seeds", given together with the literal output of the criterion. A failed run is never counted
as support or as evidence against. The better-lr rule, C1 and C2 are otherwise those of Amendment 3 (scripts/analyze_results.py); the lr is chosen by that rule on
all runs of the model, and it is the health of THAT cell which gates C1.
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import run_health as rh
from analyze_results import acc, better_lr, c1_verdict, c2_outcome, e2a_tables, load_runs
from stats import mean_ci, paired_diff_ci, verdict

L = [256, 512, 1024, 2048, 4096, 8192, 16384]


def health_for(runs_dir):
    """run_health over a directory of runs, parameters read from ckpt.pt in the same directory."""
    d = pathlib.Path(runs_dir)
    out = {}
    for r in sorted(d.iterdir()):
        if not (r / "metrics.jsonl").exists() or not (r / "summary.json").exists():
            continue
        h = rh.trace_health([json.loads(line) for line in (r / "metrics.jsonl").open()])
        if (r / "ckpt.pt").exists():
            import torch
            ck = torch.load(r / "ckpt.pt", map_location="cpu", weights_only=False)
            h["params_all_finite"] = all(torch.isfinite(v).all().item() for v in ck["model"].values())
        else:
            h["params_all_finite"] = None
        s = json.loads((r / "summary.json").read_text())
        h.update(final_eval_seq_acc=s["seq_acc"], numerically_failed=rh.numerically_failed(h["params_all_finite"], h["min_loss_scale"]))
        h["failure_reasons"] = rh.reasons(h)
        out[r.name] = h
    return out


def cell_health(health, exp, model, lr):
    """(number of seeds, number failed) for the runs of one cell, from run names such as e1_mamba_lr0.0002_s1."""
    keys = [k for k in health if k.startswith(f"{exp}_{model}_lr{lr:g}_s")]
    return len(keys), sum(health[k]["numerically_failed"] for k in keys)


def gate(literal, n, nfail):
    if n < 3:
        return f"not assessable: only {n} of 3 seeds ran"
    if nfail:
        return f"not assessable: numerical failure in {nfail} of {n} seeds (literal output of the criterion: {literal})"
    return literal


def analyse(rerun, job1, health_new, health_old):
    """rerun, job1: load_runs dicts. Mamba from rerun, transformer from job1."""
    runs = {**{k: v for k, v in rerun.items() if k[1] == "mamba"}, **{k: v for k, v in job1.items() if k[1] == "transformer"}}
    health = {**health_new, **{k: v for k, v in health_old.items() if "_transformer_" in k}}
    res = {"runs_found": {f"{e}/{m}/lr{lr:g}": sorted(s) for (e, m, lr), s in sorted(runs.items())}}
    lr_m = better_lr(runs, "mamba")
    c1 = c1_verdict(runs)
    res["better_lr"] = {m: better_lr(runs, m) for m in ("mamba", "transformer")}
    res["C1_literal"] = c1
    cells = {f"mamba@lr{lr:g}": cell_health(health, "e1", "mamba", lr) for (e, m, lr) in runs if e == "e1" and m == "mamba"}
    cells.update({f"transformer@lr{lr:g}": cell_health(health, "e1", "transformer", lr) for (e, m, lr) in runs if e == "e1" and m == "transformer"})
    res["e1_cells_health"] = {k: {"seeds": v[0], "failed": v[1]} for k, v in cells.items()}
    if lr_m is None or "mamba_seeds" not in c1:
        res["C1"] = c1["verdict"]
    else:
        nm, fm = cell_health(health, "e1", "mamba", lr_m)
        nt, ft = cell_health(health, "e1", "transformer", res["better_lr"]["transformer"])
        res["C1"] = gate(c1["verdict"], nt, ft) + " [transformer cell]" if ft else gate(c1["verdict"], nm, fm)
    e2a = e2a_tables(runs)
    res["e2a"] = e2a
    n2, f2 = cell_health(health, "e2a", "mamba", 1e-3)
    res["C2_literal"] = c2_outcome(e2a)
    res["C2"] = gate(res["C2_literal"], n2, f2)
    res["health_gate"] = {"C1": "all 3 seeds of the Mamba cell chosen by the better-lr rule (and of the transformer cell) must be healthy", "C2": "all 3 E2a Mamba seeds healthy"}
    return res, runs, health


def fmt_frac(v, tensor, step):
    return f"{v:.3f} ({tensor}, step {step})" if tensor else "-"


def tables(res, runs, health_new, health_old, pre_fix_runs):
    md = ["# Amendment 4 rerun: Mamba with the B14 fix, Job I transformers (3 seeds; 95% t-intervals, df = 2, factor 4.303)\n"]
    md.append("## Numerical health and fp16 headroom per rerun Mamba run\n")
    md.append("Failed = non-finite parameters or loss scale below 1 at a logged point. Headroom = largest |value| of an fp16 tensor over the probes (every 500 steps) as a fraction of 65,504; "
              "flagged above 0.5. The fp32 column is the largest fp32 tensor (module outputs, input of `out_proj`) in the same units: above 1.0 means it would not have fitted in fp16.\n")
    md.append("| run | failed | why | min loss scale | stopped at step | max fp16 fraction | headroom flag | max fp32 fraction of the fp16 limit | final eval seq acc |")
    md.append("|---|---|---|---|---|---|---|---|---|")
    for k, v in health_new.items():
        md.append(f"| {k} | {'**yes**' if v['numerically_failed'] else 'no'} | {'; '.join(v['failure_reasons']) or '-'} | {v['min_loss_scale']:.2g} | {v['stopped_at_step'] or '-'} | "
                  f"{fmt_frac(v['max_fp16_fraction'], v['max_fp16_tensor'], v['max_fp16_step'])} | {'**FLAG**' if v['headroom_flag'] else 'no'} | "
                  f"{fmt_frac(v['max_fp32_fraction_of_fp16_limit'], v['max_fp32_tensor'], v['max_fp32_step'])} | {v['final_eval_seq_acc']:.3f} |")
    md.append("\n## E1 accuracy by evaluation length (per-seed values 0 / 1 / 2 under each mean)\n")
    md.append("| model, lr | " + " | ".join(f"L={x}" for x in L) + " |")
    md.append("|---|" + "---|" * len(L))
    for (e, m, lr), seeds in sorted(runs.items()):
        if e != "e1":
            continue
        mark = " (better lr)" if lr == res["better_lr"][m] else ""
        cells, per = [], []
        for x in L:
            v = [acc(seeds[s], x) for s in sorted(seeds)]
            mean, half = mean_ci(v) if len(v) > 1 else (v[0], float("nan"))
            cells.append(f"{mean:.3f} +- {half:.3f}")
            per.append(" / ".join(f"{a:.3f}" for a in v))
        md.append(f"| {m}{' (rerun)' if m == 'mamba' else ' (Job I)'}, {lr:g}{mark} | " + " | ".join(cells) + " |")
        md.append("| per seed | " + " | ".join(per) + " |")
    c1 = res["C1_literal"]
    md.append(f"\n## C1\n\nLiteral output of the criterion: **{c1['verdict']}**" + (f" (Mamba at L=4096 per seed: {c1.get('mamba_acc_by_seed')}; paired difference {c1.get('paired_mean', float('nan')):+.3f} +- {c1.get('paired_half_width_95', float('nan')):.3f}, {c1.get('paired_reading')})." if "mamba_acc_by_seed" in c1 else "."))
    md.append(f"\n**Reading under rule 4a: {res['C1']}**\n")
    md.append("## E2a (selective copying L=512, 40,000 steps, sequence accuracy on 1,024 sequences)\n")
    md.append("| model | seed 0 | seed 1 | seed 2 | mean +- half-width |\n|---|---|---|---|---|")
    for m in ("mamba", "transformer"):
        if m in res["e2a"]:
            v = res["e2a"][m]["seq_acc_by_seed"]
            md.append(f"| {m}{' (rerun)' if m == 'mamba' else ' (Job I)'} | " + " | ".join(f"{v[s]:.3f}" for s in sorted(v)) + f" | {res['e2a'][m]['seq_acc_mean']:.3f} +- {res['e2a'][m]['seq_acc_half_width_95']:.3f} |")
    p = res["e2a"].get("exploratory_paired_mamba_minus_transformer")
    if p:
        md.append(f"\nExploratory paired difference (Mamba rerun minus transformer, no criterion attached): {p['mean']:+.3f} +- {p['half_width_95']:.3f}, {p['reading']}.")
    md.append(f"\n## C2\n\nLiteral output: **{res['C2_literal']}**\n\n**Reading under rule 4a: {res['C2']}**\n")
    md.append("## Pre-fix Mamba runs of Job I, for comparison only (not pooled; most of them failed numerically)\n")
    md.append("| run | failed (Job I) | L=4096 acc (E1) or seq acc (E2a) |\n|---|---|---|")
    for (e, m, lr), seeds in sorted(pre_fix_runs.items()):
        if m != "mamba":
            continue
        for s in sorted(seeds):
            name = f"{e}_mamba_lr{lr:g}_s{s}"
            val = acc(seeds[s], 4096) if e == "e1" else seeds[s]["summary"]["seq_acc"]
            md.append(f"| {name} | {'yes' if health_old[name]['numerically_failed'] else 'no'} | {val:.3f} |")
    return "\n".join(md) + "\n"


def main(rerun_dir, job1_dir, job1_health, prefix):
    rerun, job1 = load_runs(rerun_dir), load_runs(job1_dir)
    health_new = health_for(rerun_dir)
    health_old = json.loads(pathlib.Path(job1_health).read_text())
    res, runs, health = analyse(rerun, job1, health_new, health_old)
    res["health_rerun"] = health_new
    pathlib.Path(prefix + ".json").write_text(json.dumps(res, indent=1, default=str))
    pathlib.Path(prefix + ".md").write_text(tables(res, runs, health_new, health_old, job1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("runs_found", "better_lr", "C1", "C2", "e1_cells_health")}, indent=1, default=str))


if __name__ == "__main__":
    main(*sys.argv[1:5])
