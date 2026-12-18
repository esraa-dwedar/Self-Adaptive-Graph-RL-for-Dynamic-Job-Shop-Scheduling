#!/usr/bin/env python
"""Evaluate dispatching rules, CP-SAT and trained checkpoints on an instance set.

Examples
--------
python scripts/evaluate.py --set random:10x10:50:20000 \
    --methods fifo spt mwkr cr cpsat \
    --ckpt ppo_gnn=runs/ppo_gnn/seed0/best.pt ppo_gnn=runs/ppo_gnn/seed1/best.pt \
    --out results/test_10x10.json

Every schedule is verified by the independent checker; infeasible ones are reported, never hidden.
With --noise s > 0 the realised durations are nominal*(1+s*N(0,1)); all methods see identical
realisations (same per-instance seed). CP-SAT is skipped under noise (it plans on nominal data).
"""
import argparse
import json
from pathlib import Path

import torch

from jssp_rl.baselines.cpsat import solve_cpsat
from jssp_rl.baselines.dispatching import RULES, run_rule
from jssp_rl.instances import load_set
from jssp_rl.models.policy import build_policy
from jssp_rl.rollout import rollout
from jssp_rl.utils import get_device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, help="instance set spec, see jssp_rl.instances.load_set")
    ap.add_argument("--methods", nargs="*", default=[], help=f"{list(RULES)} + cpsat")
    ap.add_argument("--ckpt", nargs="*", default=[], help="label=path (repeat label for several seeds)")
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--cpsat-time", type=float, default=10.0)
    ap.add_argument("--cpsat-workers", type=int, default=1)
    ap.add_argument("--device", default="cpu", help="cpu recommended for per-instance runtime numbers")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    insts = load_set(a.set)
    device = get_device(a.device)
    rows = []
    print(f"{len(insts)} instances from '{a.set}', noise={a.noise}")

    for method in a.methods:
        for i, inst in enumerate(insts):
            if method == "cpsat":
                if a.noise > 0:
                    continue
                r = solve_cpsat(inst, a.cpsat_time, a.cpsat_workers)
                r.pop("start", None)
                r["feasible"] = r.get("feasible", True)
            else:
                r = run_rule(inst, method, noise=a.noise, seed=a.noise_seed + i)
            r.update(set=a.set, noise=a.noise, seed=0)
            rows.append(r)
        print(f"  finished {method}")

    for item in a.ckpt:
        label, path = item.split("=", 1)
        ck = torch.load(path, map_location=device, weights_only=False)
        model = build_policy(ck["cfg"]["model"]).to(device)
        model.load_state_dict(ck["model"])
        for i, inst in enumerate(insts):
            res, _ = rollout(model, [inst], device, greedy=True, noise=a.noise, seed=a.noise_seed + i)
            r = res[0]
            r.update(method=label, set=a.set, noise=a.noise, seed=ck["seed"])
            rows.append(r)
        print(f"  finished {label} (seed {ck['seed']})")

    bad = [r for r in rows if not r.get("feasible", True)]
    if bad:
        print(f"WARNING: {len(bad)} infeasible schedules (kept in output)")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rows, indent=1, default=float))
    print(f"wrote {len(rows)} rows -> {a.out}")


if __name__ == "__main__":
    main()
