#!/usr/bin/env python
"""Figures: training curves (mean +/- std over seeds) and a bar chart of the aggregated table.

    python scripts/plot_results.py --runs runs --table results/table.csv --out results/
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def curves(runs: Path, out: Path):
    plt.figure(figsize=(6, 4))
    for d in sorted(p for p in runs.iterdir() if p.is_dir()):
        series = []
        for f in sorted(d.glob("seed*/metrics.csv")):
            df = pd.read_csv(f)
            xcol = "update" if "update" in df else "epoch"
            df = df.dropna(subset=["val_ratio_to_L0"])
            series.append(df.set_index(xcol).val_ratio_to_L0)
        if not series:
            continue
        s = pd.concat(series, axis=1)
        m, sd = s.mean(axis=1), s.std(axis=1).fillna(0)
        plt.plot(m.index, m, label=f"{d.name} (n={s.shape[1]})")
        plt.fill_between(m.index, m - sd, m + sd, alpha=0.2)
    plt.xlabel("PPO update / epoch"); plt.ylabel("validation makespan / L0 (lower is better)")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(out / "training_curves.png", dpi=200); plt.close()


def bars(table: Path, out: Path):
    df = pd.read_csv(table)
    for (s, noise), g in df.groupby(["set", "noise"]):
        plt.figure(figsize=(7, 4))
        err = g.ratio_std_seeds.fillna(0)
        plt.bar(g.method, g.ratio_to_L0, yerr=err, capsize=3)
        plt.ylabel("makespan / L0"); plt.xticks(rotation=30, ha="right")
        plt.title(f"{s} (noise={noise})", fontsize=9); plt.tight_layout()
        safe = "".join(c if c.isalnum() else "_" for c in f"{s}_n{noise}")
        plt.savefig(out / f"bars_{safe}.png", dpi=200); plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--table", default=None)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True, parents=True)
    if Path(a.runs).exists():
        curves(Path(a.runs), out)
    if a.table:
        bars(Path(a.table), out)
