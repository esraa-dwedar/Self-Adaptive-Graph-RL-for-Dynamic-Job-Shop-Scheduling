"""Independent schedule feasibility checker.

Deliberately shares NO code with the environment: it only looks at start times, so a bug in the
environment's masking/bookkeeping cannot silently produce 'valid-looking' results.
"""
from __future__ import annotations

import numpy as np


def check_schedule(machines: np.ndarray, durations: np.ndarray, start: np.ndarray,
                   tol: float = 1e-6) -> tuple[bool, float, list[str]]:
    """Return (is_feasible, makespan, error_messages).

    machines/durations/start are (n_jobs, n_machines); durations must be the *realised* durations.
    """
    errors: list[str] = []
    J, M = machines.shape
    if np.any(start < -tol) or np.any(np.isnan(start)):
        errors.append("some operations are unscheduled or start before time 0")
    end = start + durations
    # job precedence
    for j in range(J):
        for k in range(1, M):
            if start[j, k] < end[j, k - 1] - tol:
                errors.append(f"precedence violated: job {j} op {k} starts before op {k-1} ends")
    # machine capacity
    for m in range(M):
        jj, kk = np.where(machines == m)
        order = np.argsort(start[jj, kk], kind="stable")
        jj, kk = jj[order], kk[order]
        for a in range(len(jj) - 1):
            if start[jj[a + 1], kk[a + 1]] < end[jj[a], kk[a]] - tol:
                errors.append(f"machine {m}: ops (j{jj[a]},k{kk[a]}) and (j{jj[a+1]},k{kk[a+1]}) overlap")
    return (len(errors) == 0), float(end.max()), errors
