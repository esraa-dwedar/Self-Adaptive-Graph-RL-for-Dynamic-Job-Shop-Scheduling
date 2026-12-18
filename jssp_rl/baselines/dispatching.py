"""Classical dispatching rules (non-delay mode). Each rule picks one job among the competing
operations, using only information the RL agent also sees (nominal durations, current ready times)."""
from __future__ import annotations

import time

import numpy as np

from ..checker import check_schedule
from ..env import JobShopEnv
from ..instances import JSSPInstance

CR_DUE_FACTOR = 1.5  # synthetic due date = 1.5 x total processing time of the job (release time 0)


def _candidates(env: JobShopEnv):
    """Non-delay candidate set: eligible operations that can start at the earliest possible time.

    This is how dispatching rules are normally run (a machine that can work never idles while an
    operation is waiting; the rule only breaks the tie between competing operations). Applying SPT/MWKR
    to *all* eligible operations regardless of readiness gives needlessly poor schedules.
    """
    jobs = np.flatnonzero(env.mask)
    k = env.next_op[jobs]
    m = env.machines[jobs, k]
    est = np.maximum(env.job_ready[jobs], env.mach_ready[m])
    keep = est <= est.min() + 1e-9
    jobs, k, est = jobs[keep], k[keep], est[keep]
    p = env.p_nom[jobs, k]
    # remaining nominal work of each job, including the candidate operation
    rem = np.array([env.p_nom[j, env.next_op[j]:].sum() for j in jobs])
    return jobs, p, est, rem


def fifo(env, rng=None):
    """First-in-first-out: the job that became available earliest."""
    jobs, p, est, rem = _candidates(env)
    return int(jobs[np.lexsort((jobs, est, env.job_ready[jobs]))[0]])


def spt(env, rng=None):
    """Shortest processing time."""
    jobs, p, est, rem = _candidates(env)
    return int(jobs[np.lexsort((jobs, est, p))[0]])


def mwkr(env, rng=None):
    """Most work remaining (job-level)."""
    jobs, p, est, rem = _candidates(env)
    return int(jobs[np.lexsort((jobs, est, -rem))[0]])


def critical_ratio(env, rng=None):
    """Smallest (due - now) / remaining work, with synthetic due dates (see CR_DUE_FACTOR)."""
    jobs, p, est, rem = _candidates(env)
    due = CR_DUE_FACTOR * env.p_nom[jobs].sum(axis=1)
    cr = (due - est) / np.maximum(rem, 1e-9)
    return int(jobs[np.lexsort((jobs, est, cr))[0]])


def random_rule(env, rng=None):
    rng = rng or np.random.default_rng()
    return int(rng.choice(np.flatnonzero(env.mask)))


RULES = {"fifo": fifo, "spt": spt, "mwkr": mwkr, "cr": critical_ratio, "random": random_rule}


def run_rule(instance: JSSPInstance, rule: str, noise: float = 0.0, seed: int = 0) -> dict:
    """Run one dispatching rule to completion and verify the schedule with the independent checker."""
    env = JobShopEnv(instance=instance, noise=noise)
    env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    fn = RULES[rule]
    t0 = time.perf_counter()
    done = False
    while not done:
        _, _, done, _, _ = env.step(fn(env, rng))
    runtime = time.perf_counter() - t0
    start, dur = env.schedule()
    ok, makespan, errs = check_schedule(instance.machines, dur, start)
    return {"method": rule, "instance": instance.name, "makespan": makespan, "feasible": ok,
            "runtime": runtime, "L0": instance.trivial_lb(), "errors": errs[:3]}
