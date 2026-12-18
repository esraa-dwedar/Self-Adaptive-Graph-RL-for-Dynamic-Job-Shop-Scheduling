import numpy as np
import pytest

from jssp_rl.baselines.cpsat import expert_actions, solve_cpsat
from jssp_rl.baselines.dispatching import RULES, run_rule
from jssp_rl.checker import check_schedule
from jssp_rl.env import JobShopEnv, N_FEATURES, build_edges
from jssp_rl.instances import load_set, parse_orlib, parse_standard, random_instance


def ft06():
    return load_set("ft06")[0]


def test_parse_and_trivial_lb():
    inst = ft06()
    assert (inst.n_jobs, inst.n_machines) == (6, 6)
    assert inst.trivial_lb() <= 55  # known optimum of ft06


def test_orlib_parser_roundtrip():
    text = "instance ft06\n+++\n description line\n 6 6\n" + (
        open("data/instances/ft06.txt").read().split("\n", 1)[1])
    parsed = parse_orlib(text)["ft06"]
    assert np.array_equal(parsed.machines, ft06().machines)


def test_edges_shapes():
    inst = ft06()
    ei, et = build_edges(inst.machines)
    J, M = inst.machines.shape
    assert ei.shape[1] == 2 * J * (M - 1) + M * J * (J - 1)
    assert set(et.tolist()) == {0, 1, 2}


def test_random_policy_always_feasible():
    """Random masked rollouts on many instances must never violate constraints (checker is independent)."""
    rng = np.random.default_rng(0)
    for _ in range(30):
        inst = random_instance(int(rng.integers(2, 8)), int(rng.integers(2, 8)), rng)
        env = JobShopEnv(instance=inst)
        env.reset(seed=0)
        done = False
        while not done:
            a = int(rng.choice(np.flatnonzero(env.mask)))
            _, _, done, _, _ = env.step(a)
        start, dur = env.schedule()
        ok, mk, errs = check_schedule(inst.machines, dur, start)
        assert ok, errs
        assert mk == pytest.approx(env.makespan)


def test_masked_action_raises():
    env = JobShopEnv(instance=ft06())
    env.reset()
    for _ in range(6):  # finish job 0
        env.step(0)
    assert not env.mask[0]
    with pytest.raises(ValueError):
        env.step(0)


def test_checker_detects_violations():
    inst = ft06()
    env = JobShopEnv(instance=inst); env.reset()
    done = False
    while not done:
        _, _, done, _, _ = env.step(int(np.flatnonzero(env.mask)[0]))
    start, dur = env.schedule()
    bad = start.copy(); bad[0, 1] = bad[0, 0]          # break job precedence
    assert not check_schedule(inst.machines, dur, bad)[0]
    bad = np.zeros_like(start)                          # everything at t=0 -> machine overlap
    assert not check_schedule(inst.machines, dur, bad)[0]


def test_reward_sums_to_lb_gap():
    inst = ft06()
    env = JobShopEnv(instance=inst)
    env.reset()
    lb0, total, done = env.lb, 0.0, False
    while not done:
        _, r, done, _, _ = env.step(int(np.flatnonzero(env.mask)[0]))
        assert r <= 1e-12  # LB never decreases without noise
        total += r
    assert total * env.L0 == pytest.approx(lb0 - env.makespan)


def test_obs_shapes_and_finite():
    env = JobShopEnv(instance=ft06())
    obs, _ = env.reset()
    assert obs["x"].shape == (36, N_FEATURES) and np.isfinite(obs["x"]).all()
    assert obs["mask"].all() and obs["eligible_nodes"].shape == (6,)


@pytest.mark.parametrize("rule", [r for r in RULES if r != "random"])
def test_dispatching_rules_feasible(rule):
    for inst in load_set("random:6x6:5:1"):
        out = run_rule(inst, rule)
        assert out["feasible"], out["errors"]
        assert out["makespan"] >= inst.trivial_lb() - 1e-9


def test_noise_changes_realised_durations_but_stays_feasible():
    inst = ft06()
    out = run_rule(inst, "spt", noise=0.3, seed=3)
    assert out["feasible"]


def test_cpsat_ft06_optimum_and_expert_replay():
    inst = ft06()
    res = solve_cpsat(inst, time_limit=20)
    assert res["optimal"] and res["makespan"] == 55  # published optimum of ft06
    env = JobShopEnv(instance=inst); env.reset()
    for a in expert_actions(inst, res["start"]):
        env.step(a)
    start, dur = env.schedule()
    ok, mk, _ = check_schedule(inst.machines, dur, start)
    assert ok and mk <= 55 + 1e-9


def test_dispatching_rules_are_non_delay_and_beat_random():
    """Regression: rules must be applied in non-delay mode (they once ranked worse than random)."""
    insts = load_set("random:6x6:15:5")
    mean = {r: np.mean([run_rule(i, r, seed=0)["makespan"] / i.trivial_lb() for i in insts]) for r in RULES}
    for rule in ("fifo", "spt", "mwkr", "cr"):
        assert mean[rule] < mean["random"], mean
