"""Masked PPO (clip objective, GAE) for graph observations with variable size.

Each update collects ``episodes_per_update`` complete episodes on freshly sampled instances, so the
agent always trains on new instances (no instance reuse across updates -> no train/val leakage).
"""
from __future__ import annotations

import csv
import time
from pathlib import Path

import numpy as np
import torch
from torch.distributions import Categorical

from ..env import make_sampler
from ..instances import load_set
from ..models.batching import collate
from ..models.policy import build_policy
from ..rollout import rollout
from ..utils import deep_copy


def gae(rewards, values, gamma: float, lam: float):
    """GAE for one finished episode (terminal value = 0)."""
    n = len(rewards)
    adv = np.zeros(n)
    last = 0.0
    for t in reversed(range(n)):
        nxt = values[t + 1] if t + 1 < n else 0.0
        delta = rewards[t] + gamma * nxt - values[t]
        last = delta + gamma * lam * last
        adv[t] = last
    return adv, adv + np.asarray(values)


def make_val_set(cfg: dict):
    ecfg = cfg["eval"]
    insts = []
    for (n, m) in cfg["env"]["val_sizes"]:
        insts += load_set(f"random:{n}x{m}:{ecfg['n_val']}:{ecfg['val_seed']}")
    return insts


class PPOTrainer:
    def __init__(self, cfg: dict, out_dir: str | Path, device):
        self.cfg, self.device = cfg, device
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.model = build_policy(cfg["model"]).to(device)
        p = cfg["ppo"]
        self.opt = torch.optim.Adam(self.model.parameters(), lr=p["lr"])
        self.sampler = make_sampler([tuple(s) for s in cfg["env"]["train_sizes"]],
                                    cfg["env"].get("p_low", 1), cfg["env"].get("p_high", 99))
        self.rng = np.random.default_rng(cfg["seed"])
        self.val_set = make_val_set(cfg)
        self.best_val = float("inf")
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.tb = SummaryWriter(str(self.out_dir / "tb"))
        except Exception:
            self.tb = None

    # ---------------------------------------------------------------- one PPO update
    def collect(self):
        p = self.cfg["ppo"]
        insts = [self.sampler(self.rng) for _ in range(p["episodes_per_update"])]
        results, trajs = rollout(self.model, insts, self.device, greedy=False,
                                 noise=self.cfg["env"].get("noise", 0.0),
                                 seed=int(self.rng.integers(1 << 30)), record=True)
        obs, act, logp, adv, ret = [], [], [], [], []
        for t in trajs:
            a, r = gae(t["rew"], t["val"], p["gamma"], p["gae_lambda"])
            obs += t["obs"]; act += t["act"]; logp += t["logp"]; adv += a.tolist(); ret += r.tolist()
        ratio = float(np.mean([r["makespan"] / r["L0"] for r in results]))
        return obs, np.array(act), np.array(logp), np.array(adv), np.array(ret), ratio

    def update(self, obs, act, logp_old, adv, ret):
        p = self.cfg["ppo"]
        n = len(obs)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        act_t = torch.tensor(act, device=self.device)
        lp_old = torch.tensor(logp_old, dtype=torch.float32, device=self.device)
        adv_t = torch.tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.tensor(ret, dtype=torch.float32, device=self.device)
        stats = {"pi": [], "v": [], "ent": [], "kl": []}
        for _ in range(p["epochs"]):
            perm = self.rng.permutation(n)
            for s in range(0, n, p["minibatch"]):
                idx = perm[s:s + p["minibatch"]]
                batch = collate([obs[i] for i in idx], self.device)
                logits, values = self.model(batch)
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(act_t[idx])
                ratio = (new_lp - lp_old[idx]).exp()
                a = adv_t[idx]
                pi_loss = -torch.min(ratio * a, ratio.clamp(1 - p["clip"], 1 + p["clip"]) * a).mean()
                v_loss = (values - ret_t[idx]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pi_loss + p["vf_coef"] * v_loss - p["ent_coef"] * ent
                self.opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), p["max_grad_norm"])
                self.opt.step()
                stats["pi"].append(pi_loss.item()); stats["v"].append(v_loss.item())
                stats["ent"].append(ent.item()); stats["kl"].append((lp_old[idx] - new_lp).mean().item())
        return {k: float(np.mean(v)) for k, v in stats.items()}

    # ---------------------------------------------------------------- validation + checkpoints
    def validate(self) -> float:
        res, _ = rollout(self.model, self.val_set, self.device, greedy=True)
        assert all(r["feasible"] for r in res), "infeasible schedule produced during validation!"
        return float(np.mean([r["makespan"] / r["L0"] for r in res]))

    def save(self, name: str, update: int, val: float | None):
        torch.save({"model": self.model.state_dict(), "cfg": deep_copy(self.cfg),
                    "seed": self.cfg["seed"], "update": update, "val": val}, self.out_dir / name)

    def train(self):
        p, e = self.cfg["ppo"], self.cfg["eval"]
        log_path = self.out_dir / "metrics.csv"
        t0 = time.time()
        with open(log_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["update", "train_ratio_to_L0", "val_ratio_to_L0", "pi_loss", "v_loss", "entropy", "kl", "elapsed_s"])
            for u in range(1, p["updates"] + 1):
                obs, act, lp, adv, ret, tr = self.collect()
                st = self.update(obs, act, lp, adv, ret)
                val = ""
                if u % e["every"] == 0 or u == p["updates"]:
                    val = self.validate()
                    if val < self.best_val:
                        self.best_val = val
                        self.save("best.pt", u, val)
                w.writerow([u, f"{tr:.5f}", val if val == "" else f"{val:.5f}", f"{st['pi']:.5f}",
                            f"{st['v']:.5f}", f"{st['ent']:.4f}", f"{st['kl']:.5f}", f"{time.time()-t0:.1f}"])
                f.flush()
                if self.tb:
                    self.tb.add_scalar("train/ratio_to_L0", tr, u)
                    self.tb.add_scalar("loss/entropy", st["ent"], u)
                    if val != "":
                        self.tb.add_scalar("val/ratio_to_L0", val, u)
                if u % max(1, e["every"]) == 0 or u == 1:
                    print(f"[update {u:4d}] train {tr:.4f}  val {val if val=='' else round(val,4)}  "
                          f"ent {st['ent']:.3f}  {time.time()-t0:.0f}s", flush=True)
        self.save("last.pt", p["updates"], self.best_val)
        return self.best_val
