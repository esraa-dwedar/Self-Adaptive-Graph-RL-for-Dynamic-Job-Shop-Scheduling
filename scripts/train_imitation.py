#!/usr/bin/env python
"""GNN-without-RL baseline: supervised imitation of CP-SAT dispatch sequences.
    python scripts/train_imitation.py --config configs/imitation_gnn.yaml --seed 0"""
import argparse
import csv
import hashlib
import json
import pickle
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from jssp_rl.algos.ppo import make_val_set
from jssp_rl.baselines.cpsat import expert_actions, solve_cpsat
from jssp_rl.env import JobShopEnv, make_sampler
from jssp_rl.models.batching import collate
from jssp_rl.models.policy import build_policy
from jssp_rl.rollout import rollout
from jssp_rl.utils import env_info, get_device, load_config, set_seed


def _solve(args):
    inst, tl, w, seed = args
    return solve_cpsat(inst, time_limit=tl, workers=w, seed=seed)


def build_dataset(cfg, cache_dir: Path):
    ic = cfg["imitation"]
    key = f"{ic['n_instances']}_{ic['cpsat_time']}_{cfg['seed']}_{cfg['env']['train_sizes']}".replace(" ", "")
    cache = cache_dir / f"imitation_{hashlib.md5(key.encode()).hexdigest()[:10]}.pkl"
    cache_dir.mkdir(parents=True, exist_ok=True)
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    rng = np.random.default_rng(cfg["seed"] + 777)
    sampler = make_sampler([tuple(s) for s in cfg["env"]["train_sizes"]])
    insts = [sampler(rng) for _ in range(ic["n_instances"])]
    print(f"Solving {len(insts)} instances with CP-SAT ({ic['cpsat_time']}s each)...", flush=True)
    with ProcessPoolExecutor(ic["parallel_jobs"]) as ex:
        sols = list(ex.map(_solve, [(i, ic["cpsat_time"], ic["cpsat_workers"], 0) for i in insts]))
    data = []
    for inst, sol in zip(insts, sols):
        if "start" not in sol:
            continue
        env = JobShopEnv(instance=inst)
        obs, _ = env.reset()
        for a in expert_actions(inst, sol["start"]):
            data.append((obs, a))
            obs, *_ = env.step(a)
    cache.write_bytes(pickle.dumps(data))
    return data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.seed is not None:
        cfg["seed"] = a.seed
    set_seed(cfg["seed"])
    device = get_device(cfg.get("device", "auto"))
    out = Path(a.out) / cfg["name"] / f"seed{cfg['seed']}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    (out / "env_info.json").write_text(json.dumps(env_info(), indent=2))

    data = build_dataset(cfg, Path(a.cache))
    print(f"{len(data)} (state, expert action) pairs")
    model = build_policy(cfg["model"]).to(device)
    ic = cfg["imitation"]
    opt = torch.optim.Adam(model.parameters(), lr=ic["lr"])
    val_set = make_val_set(cfg)
    rng = np.random.default_rng(cfg["seed"])
    best, t0 = float("inf"), time.time()
    with open(out / "metrics.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch", "ce_loss", "val_ratio_to_L0", "elapsed_s"])
        for ep in range(1, ic["epochs"] + 1):
            perm, losses = rng.permutation(len(data)), []
            model.train()
            for s in range(0, len(perm), ic["minibatch"]):
                idx = perm[s:s + ic["minibatch"]]
                batch = collate([data[i][0] for i in idx], device)
                tgt = torch.tensor([data[i][1] for i in idx], device=device)
                logits, _ = model(batch)
                loss = F.cross_entropy(logits, tgt)
                opt.zero_grad(); loss.backward(); opt.step()
                losses.append(loss.item())
            res, _ = rollout(model, val_set, device, greedy=True)
            val = float(np.mean([r["makespan"] / r["L0"] for r in res]))
            w.writerow([ep, f"{np.mean(losses):.5f}", f"{val:.5f}", f"{time.time()-t0:.1f}"]); f.flush()
            print(f"[epoch {ep:3d}] CE {np.mean(losses):.4f}  val {val:.4f}", flush=True)
            if val < best:
                best = val
                torch.save({"model": model.state_dict(), "cfg": cfg, "seed": cfg["seed"], "update": ep, "val": val},
                           out / "best.pt")
    print(f"done. best validation makespan/L0 = {best:.4f}")


if __name__ == "__main__":
    main()
