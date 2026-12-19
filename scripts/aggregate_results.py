#!/usr/bin/env python
"""Turn evaluate.py output into a mean +/- std table (std across training seeds for learned methods).

    python scripts/aggregate_results.py results/test_10x10.json [more.json ...] --csv results/table.csv

Optimality gap is computed against the best CP-SAT makespan per instance when CP-SAT rows exist
(note: CP-SAT may not have proven optimality within its time limit -> gap is to best-known-here).
`ratio` is makespan / trivial lower bound L0 and needs no reference solver.
"""
import argparse
import json

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    df = pd.concat([pd.DataFrame(json.load(open(f))) for f in a.files], ignore_index=True)
    out = []
    for (setname, noise), sub in df.groupby(["set", "noise"]):
        ref = sub[sub.method == "cpsat"].groupby("instance").makespan.min()
        sub = sub.copy()
        sub["ratio"] = sub.makespan / sub.L0
        if len(ref):
            sub["gap"] = 100 * (sub.makespan - sub.instance.map(ref)) / sub.instance.map(ref)
        for method, g in sub.groupby("method"):
            per_seed = g.groupby("seed")[["ratio"] + (["gap"] if "gap" in g else [])].mean()
            row = {"set": setname, "noise": noise, "method": method, "n_seeds": per_seed.shape[0],
                   "makespan": g.makespan.mean(), "ratio_to_L0": per_seed.ratio.mean(),
                   "ratio_std_seeds": per_seed.ratio.std(ddof=1) if len(per_seed) > 1 else np.nan,
                   "feasible_rate": g.feasible.mean(), "runtime_ms": 1000 * g.runtime.median()}
            if "gap" in per_seed:
                row["gap_%"] = per_seed.gap.mean()
                row["gap_std_seeds"] = per_seed.gap.std(ddof=1) if len(per_seed) > 1 else np.nan
            out.append(row)
    table = pd.DataFrame(out)
    pd.set_option("display.width", 200)
    try:
        print(table.round(3).to_markdown(index=False))
    except ImportError:  # tabulate not installed: fall back to plain text
        print(table.round(3).to_string(index=False))
    if a.csv:
        table.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
