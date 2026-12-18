#!/usr/bin/env python
"""Train masked PPO. Example:
    python scripts/train.py --config configs/ppo_gnn.yaml --seed 0
Outputs go to runs/<name>/seed<k>/ (config snapshot, metrics.csv, best.pt, last.pt, tensorboard)."""
import argparse
import json
from pathlib import Path

import yaml

from jssp_rl.algos.ppo import PPOTrainer
from jssp_rl.utils import env_info, get_device, load_config, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--set", nargs="*", default=[], help="overrides, e.g. ppo.updates=50")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    if a.seed is not None:
        cfg["seed"] = a.seed
    set_seed(cfg["seed"])
    out = Path(a.out) / cfg["name"] / f"seed{cfg['seed']}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg))
    (out / "env_info.json").write_text(json.dumps(env_info(), indent=2))
    trainer = PPOTrainer(cfg, out, get_device(cfg.get("device", "auto")))
    best = trainer.train()
    print(f"done. best validation makespan/L0 = {best:.4f}  -> {out}/best.pt")


if __name__ == "__main__":
    main()
