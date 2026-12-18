"""OR-Tools CP-SAT reference solver (exact / strong anytime baseline, also the imitation expert)."""
from __future__ import annotations

import time

import numpy as np

from ..instances import JSSPInstance


def solve_cpsat(instance: JSSPInstance, time_limit: float = 10.0, workers: int = 1, seed: int = 0) -> dict:
    from ortools.sat.python import cp_model

    J, M = instance.machines.shape
    dur = np.rint(instance.durations).astype(int)  # CP-SAT needs integers; benchmark data is integral
    horizon = int(dur.sum())
    model = cp_model.CpModel()
    s, iv = {}, {m: [] for m in range(M)}
    for j in range(J):
        for k in range(M):
            s[j, k] = model.NewIntVar(0, horizon, f"s_{j}_{k}")
            iv[int(instance.machines[j, k])].append(
                model.NewIntervalVar(s[j, k], int(dur[j, k]), s[j, k] + int(dur[j, k]), f"i_{j}_{k}"))
            if k > 0:
                model.Add(s[j, k] >= s[j, k - 1] + int(dur[j, k - 1]))
    for m in range(M):
        model.AddNoOverlap(iv[m])
    cmax = model.NewIntVar(0, horizon, "cmax")
    for j in range(J):
        model.Add(cmax >= s[j, M - 1] + int(dur[j, M - 1]))
    model.Minimize(cmax)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit)
    solver.parameters.num_workers = int(workers)
    solver.parameters.random_seed = int(seed)
    t0 = time.perf_counter()
    status = solver.Solve(model)
    runtime = time.perf_counter() - t0
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return {"method": "cpsat", "instance": instance.name, "makespan": float("nan"),
                "status": solver.StatusName(status), "runtime": runtime, "feasible": False}
    start = np.array([[solver.Value(s[j, k]) for k in range(M)] for j in range(J)], dtype=float)
    return {"method": "cpsat", "instance": instance.name, "makespan": float(solver.ObjectiveValue()),
            "lower_bound": float(solver.BestObjectiveBound()), "optimal": status == cp_model.OPTIMAL,
            "status": solver.StatusName(status), "runtime": runtime, "start": start,
            "L0": instance.trivial_lb()}


def expert_actions(instance: JSSPInstance, start: np.ndarray) -> list[int]:
    """Job-index dispatch sequence that reproduces a schedule (ops sorted by start time)."""
    J, M = start.shape
    ops = sorted(((start[j, k], j, k) for j in range(J) for k in range(M)))
    return [j for _, j, _ in ops]
