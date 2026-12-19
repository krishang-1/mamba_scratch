"""The budget rule of Amendment 18 (scripts/budget_rule.py), checked by simulating the job's lanes with run times that overshoot their estimates."""
import heapq
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
import budget_rule  # noqa: E402

# Job r (REPORT section 26): queue order, Amendment 17d estimates (Job K) and the measured times (results/t4_job_r.json)
JOB_R_FIRST = [("m16s0", 595, 795.5), ("m4s0", 595, 745.9)]
JOB_R_REST = [("m16s1", 595, 791.6), ("t16s1", 476, 718.5), ("m4s1", 595, 746.3), ("t4s1", 476, 656.1),
              ("m16s2", 595, 789.3), ("t16s2", 476, 714.4), ("m4s2", 595, 746.0), ("t4s2", 476, 656.0)]
JOB_R_REST = [("t16s0", 476, 714.9), ("t4s0", 476, 647.5)] + JOB_R_REST      # m4s2 and t4s2 did not run in job r: their times here are assumed (as seed 1)


def amendment9(used, running, next_est, now):
    return used + sum(max(0.0, 1.1 * est - (now - t)) for t, est in running) + 1.1 * next_est


def simulate(first, rest, cap, rule, lanes=2):
    """Event simulation of job_e3.lanes(): the first runs start without the rule; then each free lane takes the queue head if rule(...) <= cap,
    otherwise the queue is cleared. Returns (GPU seconds spent, names of the runs started)."""
    used, running, started, events, queue = 0.0, {}, [], [], list(rest)
    free = list(range(lanes))
    for name, est, actual in first:
        g = free.pop(0)
        running[name] = (0.0, est)
        started.append(name)
        heapq.heappush(events, (actual, name, g, actual))
    now = 0.0
    while True:
        while free and queue:
            name, est, actual = queue[0]
            if rule(used, list(running.values()), est, now) > cap:
                queue.clear()
                break
            queue.pop(0)
            g = free.pop(0)
            running[name] = (now, est)
            started.append(name)
            heapq.heappush(events, (now + actual, name, g, actual))
        if not events:
            return used, started
        now, name, g, actual = heapq.heappop(events)
        del running[name]
        used += actual
        free.append(g)


def test_projected_is_the_formula_of_amendment_18():
    # 100 s done; one run of estimate 200 started 50 s ago counts its whole worst case, 300 s (the 50 s it has run are in no other term); next run of estimate 40
    assert budget_rule.WORST == 1.5
    assert budget_rule.projected(100.0, [(10.0, 200)], 40, now=60.0) == 100.0 + 300.0 + 60.0
    assert budget_rule.projected(0.0, [(0.0, 100)], 10, now=500.0) == 500.0 + 15.0      # a run past its worst case counts the time it has taken


def test_amendment_9_reproduces_job_r_overshoot():
    # the old rule with job r's estimates and its measured times goes over the 7,200 s cap, as job r did (7,320.1 s; the simulation, without start-up
    # overheads, starts one run more than the job did and spends 8,066 s)
    used, started = simulate(JOB_R_FIRST, JOB_R_REST, 7200, amendment9)
    assert used > 7200


def test_amendment_18_stays_under_the_cap_when_runs_overshoot_their_estimates():
    # the same estimates and the same overshooting times (1.25 to 1.51 x the estimates): the new rule stops earlier and stays under the cap
    used, started = simulate(JOB_R_FIRST, JOB_R_REST, 7200, budget_rule.projected)
    assert used <= 7200 and len(started) < 10


def test_amendment_18_bound_holds_for_any_overshoot_up_to_the_worst_case():
    for ratio in (1.0, 1.2, 1.4, 1.5):
        for cap in (1000, 1800, 3000, 7200):
            rest = [(f"r{i}", est, ratio * est) for i, est in enumerate([300, 250, 400, 120, 330, 280, 90, 410])]
            used, _ = simulate([], rest, cap, budget_rule.projected)
            assert used <= cap + 1e-9, (ratio, cap, used)


def test_job_s_plan_fits_the_cap_in_series_but_not_in_parallel():
    # Amendment 18b: estimates 746 / 656 s (job r at 4 pairs), cap 1,800 s. At job r's times both runs start in series;
    # in parallel the transformer could not start (1.5 x (746 + 656) = 2,103 s > 1,800 s).
    plan = [("mamba", 746, 746.3), ("transformer", 656, 656.1)]
    used, started = simulate([], plan, 1800, budget_rule.projected, lanes=1)
    assert started == ["mamba", "transformer"] and used <= 1800
    _, started = simulate([], plan, 1800, budget_rule.projected, lanes=2)
    assert started == ["mamba"]
    _, started = simulate([], [("mamba", 746, 817.0), ("transformer", 656, 656.0)], 1800, budget_rule.projected, lanes=1)
    assert started == ["mamba"]                                  # a Mamba run over 816 s leaves no room for the transformer
