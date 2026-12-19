"""The budget rule of Amendment 18 (operational; replaces Amendment 9's for jobs from s on).

A run starts only if  used + sum over runs in progress of max(WORST x estimate, elapsed) + WORST x its own estimate  <=  cap,
with WORST = 1.5, `used` the GPU seconds of finished runs, and every estimate taken from the latest measured run times at that shape. A run in
progress counts with its whole worst-case time, not only what is left of it: the time it has already spent is in no other term (Amendment 9's
formula, used + 1.1 x estimate - elapsed, left it out). If no run takes longer than WORST x its
estimate, the GPU seconds spent never exceed the cap: at every start the sum on the left bounds the final total of everything started so far,
and a finished run only replaces its bound by its actual time. Job r (Amendment 9, margin 1.1) went 1.7% over its cap: its runs took
1.25 to 1.51 x their estimates, and its formula left out the time already spent by the runs in progress (REPORT section 26).
"""
WORST = 1.5


def projected(used_s, running, next_est, now, worst=WORST):
    """used_s: GPU seconds of finished runs; running: (start time, estimate) per run in progress; next_est: estimate of the run to start."""
    return used_s + sum(max(worst * est, now - t) for t, est in running) + worst * next_est
