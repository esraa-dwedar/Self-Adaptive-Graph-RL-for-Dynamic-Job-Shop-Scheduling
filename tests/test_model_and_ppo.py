import numpy as np
import torch

from jssp_rl.algos.ppo import PPOTrainer, gae
from jssp_rl.env import JobShopEnv
from jssp_rl.instances import load_set
from jssp_rl.models.batching import collate
from jssp_rl.models.policy import build_policy
from jssp_rl.rollout import rollout


def _obs(n_jobs, n_machines, seed=0):
    inst = load_set(f"random:{n_jobs}x{n_machines}:1:{seed}")[0]
    return JobShopEnv(instance=inst).reset(seed=0)[0]


def test_batch_forward_with_mixed_sizes_and_masking():
    obs = [_obs(3, 3), _obs(5, 4, 1)]
    obs[0]["mask"][1] = False
    for kind, me in [("gnn", True), ("gnn", False), ("mlp", True)]:
        model = build_policy({"encoder": kind, "hidden": 16, "layers": 2, "use_machine_edges": me})
        logits, values = model(collate(obs))
        assert logits.shape == (2, 5) and values.shape == (2,)
        assert logits[0, 1] < -1e8 and logits[0, 3] < -1e8  # masked + padded slots get ~zero probability
        assert torch.isfinite(values).all()


def test_graph_batch_equals_single_graph():
    """Batching must not leak information across graphs."""
    torch.manual_seed(0)
    model = build_policy({"encoder": "gnn", "hidden": 16, "layers": 2}).eval()
    a, b = _obs(4, 4), _obs(3, 3, 2)
    la, _ = model(collate([a]))
    lab, _ = model(collate([a, b]))
    assert torch.allclose(la[0, :4], lab[0, :4], atol=1e-5)


def test_gnn_ablation_changes_output():
    torch.manual_seed(0)
    full = build_policy({"encoder": "gnn", "hidden": 16, "layers": 2, "use_machine_edges": True}).eval()
    abl = build_policy({"encoder": "gnn", "hidden": 16, "layers": 2, "use_machine_edges": False}).eval()
    abl.load_state_dict(full.state_dict())
    o = _obs(4, 4)
    assert not torch.allclose(full(collate([o]))[0], abl(collate([o]))[0])


def test_policy_rollout_is_feasible_on_unseen_sizes():
    model = build_policy({"encoder": "gnn", "hidden": 16, "layers": 2})
    insts = load_set("random:8x5:3:7")
    res, _ = rollout(model, insts, "cpu", greedy=True)
    assert all(r["feasible"] for r in res)
    res, tr = rollout(model, insts, "cpu", greedy=False, record=True)
    assert all(r["feasible"] for r in res) and len(tr[0]["act"]) == 40


def test_gae_matches_returns_when_gamma_lambda_one_and_perfect_values():
    r = [-1.0, -2.0, -3.0]
    adv, ret = gae(r, [-6.0, -5.0, -3.0], 1.0, 1.0)
    assert np.allclose(adv, 0) and np.allclose(ret, [-6, -5, -3])


def test_ppo_smoke_run(tmp_path):
    cfg = {"seed": 0, "env": {"train_sizes": [[3, 3]], "val_sizes": [[3, 3]]},
           "model": {"encoder": "gnn", "hidden": 16, "layers": 2},
           "ppo": {"updates": 2, "episodes_per_update": 4, "epochs": 1, "minibatch": 16, "lr": 1e-3,
                   "gamma": 1.0, "gae_lambda": 0.95, "clip": 0.2, "vf_coef": 0.5, "ent_coef": 0.01,
                   "max_grad_norm": 0.5},
           "eval": {"every": 1, "n_val": 3, "val_seed": 1}}
    tr = PPOTrainer(cfg, tmp_path, torch.device("cpu"))
    tr.train()
    assert (tmp_path / "best.pt").exists() and (tmp_path / "last.pt").exists()
    assert (tmp_path / "metrics.csv").exists()


def test_reduced_feature_set_and_backward_compat():
    from jssp_rl.env import FEATURE_SETS
    inst = load_set("random:4x4:1:3")[0]
    full = JobShopEnv(instance=inst).reset(seed=0)[0]
    red = JobShopEnv(instance=inst, feature_set="reduced").reset(seed=0)[0]
    assert full["x"].shape[1] == 9 and red["x"].shape[1] == 7
    assert np.array_equal(red["x"], full["x"][:, FEATURE_SETS["reduced"]])
    # a cfg without "feature_set" (all checkpoints from the main experiment) must still mean "full"
    old = build_policy({"encoder": "gnn", "hidden": 16, "layers": 2})
    assert old.feature_set == "full"
    old(collate([full]))
    new = build_policy({"encoder": "mlp", "hidden": 16, "layers": 2, "feature_set": "reduced"})
    new(collate([red]))
    res, _ = rollout(new, [inst], "cpu", greedy=True)   # rollout must build envs with the model's feature set
    assert res[0]["feasible"]


def test_sum_aggregation_option_defaults_to_mean_and_is_finite_on_large_graphs():
    cfg = {"encoder": "gnn", "hidden": 16, "layers": 2, "feature_set": "reduced"}
    assert build_policy(cfg).aggregation == "mean"        # old configs / checkpoints keep the main-experiment behaviour
    torch.manual_seed(0)
    mean_m = build_policy(cfg).eval()
    sum_m = build_policy({**cfg, "aggregation": "sum"}).eval()
    sum_m.load_state_dict(mean_m.state_dict())
    inst = load_set("random:20x20:1:4")[0]
    obs = JobShopEnv(instance=inst, feature_set="reduced").reset(seed=0)[0]
    lm, _ = mean_m(collate([obs])); ls, vs = sum_m(collate([obs]))
    assert not torch.allclose(lm, ls)
    assert torch.isfinite(ls[obs["mask"][None]]).all() and torch.isfinite(vs).all()
