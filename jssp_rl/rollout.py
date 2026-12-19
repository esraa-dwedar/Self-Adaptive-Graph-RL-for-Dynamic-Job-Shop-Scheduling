"""Lock-step batched rollouts of a policy over several environments (used for training data
collection, validation and final evaluation)."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.distributions import Categorical

from .checker import check_schedule
from .env import JobShopEnv
from .instances import JSSPInstance
from .models.batching import collate


@torch.no_grad()
def rollout(model, instances: list[JSSPInstance], device, greedy: bool = True, noise: float = 0.0,
            seed: int = 0, record: bool = False, rng: torch.Generator | None = None):
    """Run ``model`` on every instance simultaneously.

    Returns (results, trajectories). ``trajectories`` is only filled when ``record`` is True and holds,
    per instance, lists of obs / action / logp / value / reward.
    """
    was_training = model.training
    model.eval()
    envs = [JobShopEnv(noise=noise, feature_set=getattr(model, "feature_set", "full")) for _ in instances]
    obs = [env.reset(seed=seed + i, options={"instance": inst})[0]
           for i, (env, inst) in enumerate(zip(envs, instances))]
    traj = [dict(obs=[], act=[], logp=[], val=[], rew=[]) for _ in instances]
    done = [False] * len(instances)
    t0 = time.perf_counter()
    while not all(done):
        active = [i for i, d in enumerate(done) if not d]
        batch = collate([obs[i] for i in active], device)
        logits, values = model(batch)
        dist = Categorical(logits=logits)
        actions = logits.argmax(-1) if greedy else dist.sample(generator=rng) if rng is not None else dist.sample()
        logps = dist.log_prob(actions)
        for pos, i in enumerate(active):
            a = int(actions[pos])
            o_prev = obs[i]
            obs[i], r, term, _, _ = envs[i].step(a)
            if record:
                t = traj[i]
                t["obs"].append(o_prev); t["act"].append(a)
                t["logp"].append(float(logps[pos])); t["val"].append(float(values[pos])); t["rew"].append(r)
            done[i] = term
    runtime = (time.perf_counter() - t0) / max(len(instances), 1)
    results = []
    for env, inst in zip(envs, instances):
        start, dur = env.schedule()
        ok, makespan, errs = check_schedule(inst.machines, dur, start)
        results.append({"instance": inst.name, "makespan": makespan, "feasible": ok, "L0": inst.trivial_lb(),
                        "runtime": runtime, "errors": errs[:3]})
    model.train(was_training)
    return results, traj
