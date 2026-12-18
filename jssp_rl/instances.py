"""Job-shop instances: container, random generator, and benchmark file parsers.

Conventions
-----------
* ``machines[j, k]`` is the machine (0-indexed) used by the k-th operation of job j.
* ``durations[j, k]`` is its processing time.
* Every job visits every machine exactly once (classic JSSP), so the shape is (n_jobs, n_machines).
"""
from __future__ import annotations

import glob
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(eq=False)
class JSSPInstance:
    name: str
    machines: np.ndarray   # (J, M) int
    durations: np.ndarray  # (J, M) float
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self.machines = np.asarray(self.machines, dtype=np.int64)
        self.durations = np.asarray(self.durations, dtype=np.float64)
        assert self.machines.shape == self.durations.shape and self.machines.ndim == 2
        J, M = self.machines.shape
        for j in range(J):
            if sorted(self.machines[j].tolist()) != list(range(M)):
                raise ValueError(f"{self.name}: job {j} must visit every machine exactly once")

    @property
    def n_jobs(self) -> int:
        return self.machines.shape[0]

    @property
    def n_machines(self) -> int:
        return self.machines.shape[1]

    def trivial_lb(self) -> float:
        """max(longest job, most loaded machine): the classic trivial makespan lower bound."""
        job_len = self.durations.sum(axis=1).max()
        mach_load = np.bincount(self.machines.ravel(), weights=self.durations.ravel(),
                                minlength=self.n_machines).max()
        return float(max(job_len, mach_load))


def random_instance(n_jobs: int, n_machines: int, rng: np.random.Generator,
                    low: int = 1, high: int = 99, name: str | None = None) -> JSSPInstance:
    """Taillard-style random instance: integer durations U[low, high], random machine order per job."""
    machines = np.stack([rng.permutation(n_machines) for _ in range(n_jobs)])
    durations = rng.integers(low, high + 1, size=(n_jobs, n_machines)).astype(float)
    return JSSPInstance(name or f"rand_{n_jobs}x{n_machines}", machines, durations)


# ----------------------------------------------------------------------------- parsers
def _clean_lines(text: str) -> list[str]:
    return [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def parse_standard(text: str, name: str = "inst") -> JSSPInstance:
    """'n m' header followed by n lines of m (machine, duration) pairs (JSPLIB / many repos)."""
    lines = _clean_lines(text)
    n, m = map(int, lines[0].split()[:2])
    rows = [list(map(int, ln.split())) for ln in lines[1:1 + n]]
    arr = np.array(rows)
    if arr.shape != (n, 2 * m):
        raise ValueError(f"{name}: expected {n} rows of {2*m} ints, got {arr.shape}")
    return JSSPInstance(name, arr[:, 0::2], arr[:, 1::2].astype(float))


def parse_taillard(text: str, name: str = "inst") -> JSSPInstance:
    """Original Taillard format: header line, 'Times' matrix, 'Machines' matrix (1-indexed)."""
    lines = _clean_lines(text)
    header = next(i for i, ln in enumerate(lines) if re.fullmatch(r"[\d\s]+", ln))
    n, m = map(int, lines[header].split()[:2])
    t_idx = next(i for i, ln in enumerate(lines) if ln.lower().startswith("times"))
    m_idx = next(i for i, ln in enumerate(lines) if ln.lower().startswith("machines"))
    dur = np.array([list(map(int, ln.split())) for ln in lines[t_idx + 1:t_idx + 1 + n]], dtype=float)
    mach = np.array([list(map(int, ln.split())) for ln in lines[m_idx + 1:m_idx + 1 + n]]) - 1
    return JSSPInstance(name, mach, dur)


def parse_orlib(text: str) -> dict[str, JSSPInstance]:
    """OR-Library 'jobshop1.txt' style file containing several 'instance <name>' blocks."""
    lines = text.splitlines()
    out, i = {}, 0
    while i < len(lines):
        if lines[i].strip().lower().startswith("instance"):
            name = lines[i].split()[1]
            i += 1
            while not re.fullmatch(r"\s*\d+\s+\d+\s*", lines[i]):  # skip description lines
                i += 1
            n, m = map(int, lines[i].split())
            block = "\n".join([f"{n} {m}"] + [lines[i + 1 + r] for r in range(n)])
            out[name] = parse_standard(block, name)
            i += n
        i += 1
    return out


def load_file(path: str | Path, fmt: str = "standard") -> JSSPInstance:
    path = Path(path)
    text = path.read_text()
    parser = {"standard": parse_standard, "taillard": parse_taillard}[fmt]
    return parser(text, path.stem)


# ----------------------------------------------------------------------------- instance sets
def load_set(spec: str) -> list[JSSPInstance]:
    """Resolve an instance-set specification.

    * ``random:10x10:50[:seed]``  -> 50 random 10x10 instances (default seed 0)
    * ``ft06``                     -> built-in instance from ``data/instances/<name>.txt``
    * ``file:<path>[:fmt]``        -> single file (fmt: standard | taillard)
    * ``glob:<pattern>[:fmt]``     -> all matching files, sorted by name
    * ``a+b``                      -> concatenation of several specs
    """
    if "+" in spec:
        return [inst for part in spec.split("+") for inst in load_set(part)]
    kind, *rest = spec.split(":")
    if kind == "random":
        n, m = map(int, rest[0].lower().split("x"))
        count = int(rest[1])
        seed = int(rest[2]) if len(rest) > 2 else 0
        rng = np.random.default_rng(seed)
        return [random_instance(n, m, rng, name=f"rand_{n}x{m}_s{seed}_{i}") for i in range(count)]
    if kind == "file":
        return [load_file(rest[0], rest[1] if len(rest) > 1 else "standard")]
    if kind == "glob":
        fmt = rest[1] if len(rest) > 1 else "standard"
        return [load_file(p, fmt) for p in sorted(glob.glob(rest[0]))]
    builtin = REPO_ROOT / "data" / "instances" / f"{spec}.txt"
    if builtin.exists():
        return [load_file(builtin)]
    raise ValueError(f"Unknown instance spec: {spec!r}")
