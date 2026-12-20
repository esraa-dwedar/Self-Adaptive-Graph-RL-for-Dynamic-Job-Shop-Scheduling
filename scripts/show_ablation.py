#!/usr/bin/env python
"""Print the four models of interest (full vs reduced features) from the combined table."""
import sys

import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "results/summary_table_ablation.csv"
df = pd.read_csv(path)
keep = ["ppo_gnn", "ppo_mlp", "ppo_gnn_reduced", "ppo_mlp_reduced", "ppo_gnn_reduced_sum", "mwkr", "cpsat"]
df = df[df.method.isin(keep)].copy()
df["method"] = pd.Categorical(df.method, categories=keep, ordered=True)
df = df.sort_values(["set", "noise", "method"])
cols = ["method", "n_seeds", "gap_%", "gap_std_seeds", "ratio_to_L0", "ratio_std_seeds", "feasible_rate"]
pd.set_option("display.width", 200)
for (s, noise), g in df.groupby(["set", "noise"], sort=False):
    print(f"\n=== {s}   noise={noise} ===")
    print(g[[c for c in cols if c in g.columns]].round(3).to_string(index=False))
