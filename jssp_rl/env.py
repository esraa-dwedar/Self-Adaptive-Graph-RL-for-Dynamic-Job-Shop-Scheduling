"""Gymnasium environment for job-shop scheduling on a disjunctive graph.

Decision process
----------------
* One step = dispatch the next unscheduled operation of one job. The operation is appended to its
  machine at the earliest feasible time ``max(job_ready, machine_ready)`` (semi-active schedule).
  Every semi-active schedule (including an optimal one) is reachable by some dispatch order.
* Action  : job index ``j`` (Discrete(n_jobs)); ``mask[j]`` is False once job j is finished.
            Because only the *next* operation of a job is ever eligible, precedence constraints
            hold by construction; machine capacity holds because ops are appended.
* Reward  : (LB_before - LB_after) / L0, where LB is a makespan lower bound (see ``_lower_bound``)
            and L0 is the instance's trivial lower bound (scale-free). The undiscounted return is
            (LB_initial - makespan) / L0 when durations are deterministic.
* Done    : all operations scheduled.

Graph (static structure, dynamic node features)
-----------------------------------------------
Nodes: one per operation, id = j * n_machines + k.
Edge types: 0 job-precedence forward, 1 job-precedence backward, 2 machine-sharing (all ordered pairs
of operations that need the same machine; the unresolved disjunctive arcs).

Robustness hook
---------------
``noise > 0`` makes realised durations differ from the nominal ones the agent observes
(p_actual = p_nominal * (1 + noise * N(0,1)), clipped at 0.1 * p_nominal). Breakdowns / urgent jobs are
a planned extension (see README).
"""
from __future__ import annotations

from typing import Callable

import gymnasium as gym
import numpy as np

from .instances import JSSPInstance

N_FEATURES = 9
N_EDGE_TYPES = 3
# Feature sets (indices into FEATURE_NAMES). "full" is the main experiment (default, unchanged).
# "reduced" drops the two *structural aggregates* that message passing could in principle recompute
# from the scheduled flag + processing times (job_remaining_work, machine_remaining_work). The timing
# features (est. completion, machine free time, job ready time) are kept: they depend on the schedule
# built so far and cannot be recovered from the static graph, so dropping them would make the task
# partially unobservable for every model.
FEATURE_SETS = {"full": [0, 1, 2, 3, 4, 5, 6, 7, 8], "reduced": [0, 1, 2, 3, 6, 7, 8]}


def feature_dim(feature_set: str = "full") -> int:
    return len(FEATURE_SETS[feature_set])

EDGE_FWD, EDGE_BWD, EDGE_MACH = 0, 1, 2
FEATURE_NAMES = [
    "scheduled", "eligible", "proc_time/pmax", "est_completion/L0", "job_remaining_work/L0",
    "machine_remaining_work/L0", "position_in_job/M", "machine_free_time/L0", "job_ready_time/L0",
]


def build_edges(machines: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Static edge_index (2, E) and edge_type (E,) of the disjunctive graph."""
    J, M = machines.shape
    src, dst, typ = [], [], []
    for j in range(J):
        ids = j * M + np.arange(M)
        src += [ids[:-1], ids[1:]]
        dst += [ids[1:], ids[:-1]]
        typ += [np.full(M - 1, EDGE_FWD), np.full(M - 1, EDGE_BWD)]
    for m in range(M):
        ids = np.flatnonzero(machines.ravel() == m)
        a, b = np.meshgrid(ids, ids, indexing="ij")
        keep = a != b
        src.append(a[keep]); dst.append(b[keep]); typ.append(np.full(keep.sum(), EDGE_MACH))
    return (np.stack([np.concatenate(src), np.concatenate(dst)]).astype(np.int64),
            np.concatenate(typ).astype(np.int64))


class JobShopEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, instance: JSSPInstance | None = None,
                 sampler: Callable[[np.random.Generator], JSSPInstance] | None = None,
                 noise: float = 0.0, feature_set: str = "full"):
        self.feature_set = feature_set
        self.feature_idx = FEATURE_SETS[feature_set]
        self.fixed_instance = instance
        self.sampler = sampler
        self.noise = float(noise)
        self.rng = np.random.default_rng()
        self.instance: JSSPInstance | None = None

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        inst = options.get("instance") or self.fixed_instance
        if inst is None:
            if self.sampler is None:
                raise ValueError("Provide an instance, a sampler, or options={'instance': ...}")
            inst = self.sampler(self.rng)
        self.instance = inst
        J, M = inst.machines.shape
        self.J, self.M = J, M
        self.machines = inst.machines
        self.p_nom = inst.durations
        if self.noise > 0:
            z = self.rng.standard_normal((J, M))
            self.p_act = np.maximum(self.p_nom * (1.0 + self.noise * z), 0.1 * self.p_nom)
        else:
            self.p_act = self.p_nom.copy()
        self.L0 = inst.trivial_lb()
        self.p_max = float(self.p_nom.max())
        self.edge_index, self.edge_type = build_edges(self.machines)
        self.next_op = np.zeros(J, dtype=np.int64)
        self.job_ready = np.zeros(J)
        self.mach_ready = np.zeros(M)
        self.start = np.full((J, M), -1.0)
        self.end = np.zeros((J, M))
        self.n_scheduled = 0
        self.lb = self._lower_bound()
        return self._obs(), {"L0": self.L0}

    def step(self, action: int):
        a = int(action)
        if not (0 <= a < self.J) or self.next_op[a] >= self.M:
            raise ValueError(f"Invalid (masked) action {a}")
        k = self.next_op[a]
        m = self.machines[a, k]
        s = max(self.job_ready[a], self.mach_ready[m])
        e = s + self.p_act[a, k]
        self.start[a, k], self.end[a, k] = s, e
        self.job_ready[a] = e
        self.mach_ready[m] = e
        self.next_op[a] += 1
        self.n_scheduled += 1
        new_lb = self._lower_bound()
        reward = (self.lb - new_lb) / self.L0
        self.lb = new_lb
        done = self.n_scheduled == self.J * self.M
        info = {}
        if done:
            info = {"makespan": float(self.end.max()), "L0": self.L0,
                    "ratio_to_L0": float(self.end.max() / self.L0)}
        return self._obs(), float(reward), done, False, info

    # ------------------------------------------------------------------ helpers
    @property
    def mask(self) -> np.ndarray:
        return self.next_op < self.M

    @property
    def makespan(self) -> float:
        return float(self.end.max())

    def schedule(self) -> tuple[np.ndarray, np.ndarray]:
        """(start times, realised durations) for the independent checker."""
        return self.start.copy(), self.p_act.copy()

    def _unscheduled(self) -> np.ndarray:
        return np.arange(self.M)[None, :] >= self.next_op[:, None]

    def _estimated_ends(self, unsched: np.ndarray) -> np.ndarray:
        """Realised end for scheduled ops; optimistic (nominal, no future machine conflicts) for the rest."""
        p_un = np.where(unsched, self.p_nom, 0.0)
        cum = np.cumsum(p_un, axis=1)
        nxt = np.minimum(self.next_op, self.M - 1)
        base = np.maximum(self.job_ready, self.mach_ready[self.machines[np.arange(self.J), nxt]])
        base = np.where(self.next_op >= self.M, 0.0, base)
        return np.where(unsched, base[:, None] + cum, self.end)

    def _lower_bound(self) -> float:
        """Makespan lower bound: job chains started at the earliest feasible time of their next op."""
        return float(self._estimated_ends(self._unscheduled())[:, -1].max())

    def _obs(self) -> dict:
        J, M = self.J, self.M
        unsched = self._unscheduled()
        ends = self._estimated_ends(unsched)
        p_un = np.where(unsched, self.p_nom, 0.0)
        cum = np.cumsum(p_un, axis=1)
        job_rem = np.where(unsched, p_un.sum(1, keepdims=True) - (cum - p_un), 0.0)
        mach_rem_total = np.bincount(self.machines.ravel(), weights=p_un.ravel(), minlength=M)
        mach_rem = np.where(unsched, mach_rem_total[self.machines], 0.0)
        k_idx = np.broadcast_to(np.arange(M)[None, :], (J, M))
        eligible = k_idx == self.next_op[:, None]
        L0 = self.L0
        feats = np.stack([
            (~unsched).astype(float),
            eligible.astype(float),
            self.p_nom / self.p_max,
            ends / L0,
            job_rem / L0,
            mach_rem / L0,
            k_idx / M,
            self.mach_ready[self.machines] / L0,
            np.broadcast_to(self.job_ready[:, None], (J, M)) / L0,
        ], axis=-1).reshape(J * M, N_FEATURES)[:, self.feature_idx].astype(np.float32)
        elig_nodes = np.arange(J) * M + np.minimum(self.next_op, M - 1)
        return {"x": feats, "edge_index": self.edge_index, "edge_type": self.edge_type,
                "eligible_nodes": elig_nodes.astype(np.int64), "mask": self.mask.copy()}


def make_sampler(sizes: list[tuple[int, int]], low: int = 1, high: int = 99):
    """Sampler drawing a random size from ``sizes`` and a random instance of that size."""
    from .instances import random_instance

    def sample(rng: np.random.Generator) -> JSSPInstance:
        n, m = sizes[rng.integers(len(sizes))]
        return random_instance(int(n), int(m), rng, low, high)
    return sample
