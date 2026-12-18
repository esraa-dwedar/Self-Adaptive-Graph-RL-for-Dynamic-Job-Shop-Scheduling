# Graph RL for Job-Shop Scheduling (GNN + masked PPO)

Undergraduate research project: **Self-adaptive graph reinforcement learning for dynamic job-shop scheduling.**


A job-shop instance is modelled as a **disjunctive graph**; a **relational GNN** encodes it and a
**masked PPO** agent dispatches one operation at a time. The repo contains the environment, an independent
feasibility checker, classical baselines (FIFO / SPT / MWKR / CR / random / OR-Tools CP-SAT), the GNN + PPO
agent, two controlled variants (MLP-instead-of-GNN, no machine edges), a GNN-without-RL (imitation) baseline,
and scripts that produce the tables/figures the assignment asks for.

**Status:** core framework complete and unit-tested. *No final experimental results are included yet* – run the
experiments (below) and report only what you measure. Dynamic disruptions beyond processing-time noise
(breakdowns, urgent jobs) are a planned extension (see [Roadmap](#roadmap)).

---

## 1. Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch                  # pick the build for your machine: https://pytorch.org/get-started/locally/
pip install -e ".[dev]"
pytest -q                          # 21 tests: env feasibility, checker, rules, CP-SAT optimum of ft06, GNN batching, PPO smoke run

# ~2 min sanity run
python scripts/train.py --config configs/ppo_gnn.yaml --seed 0 --set ppo.updates=60 env.train_sizes='[[6,6]]' env.val_sizes='[[6,6]]'
python scripts/evaluate.py --set random:6x6:20:10000 --methods fifo spt mwkr cr random cpsat \
       --ckpt ppo_gnn=runs/ppo_gnn/seed0/best.pt --out results/smoke.json
python scripts/aggregate_results.py results/smoke.json
```

Full study (5 seeds, all baselines, generalization + robustness, tables, figures): `bash scripts/run_all.sh`
(`SEEDS="0 1" bash scripts/run_all.sh` for a quicker pass).

Software used while developing: Python 3.12, PyTorch 2.x, Gymnasium 1.x, OR-Tools 9.x, NumPy, pandas, PyYAML, matplotlib.
Each training run stores `config.yaml` and `env_info.json` (versions, hardware) next to its checkpoints.

## 2. Repository layout

```
jssp_rl/
  instances.py        instance container, random generator, parsers (standard / Taillard / OR-Library), load_set()
  env.py              Gymnasium env + disjunctive-graph construction + node features + reward
  checker.py          independent schedule validator (shares no code with env.py)
  baselines/          dispatching.py (FIFO, SPT, MWKR, CR, random), cpsat.py (OR-Tools, imitation expert)
  models/             batching.py (graph batching), policy.py (GNN / MLP encoders, pointer actor, critic)
  algos/ppo.py        masked PPO with GAE
  rollout.py          batched policy rollouts (training data, validation, evaluation)
configs/              one YAML per method; all hyper-parameters live here
scripts/              train, train_imitation, evaluate, aggregate_results, plot_results, download_benchmarks, run_all.sh
tests/                pytest suite (also run by GitHub Actions)
data/                 ft06 fixture; benchmark downloads go to data/benchmarks (git-ignored)
runs/  results/       outputs (git-ignored by default)
```

## 3. Problem formulation (what the report's Sections 5–6 should say)

**Graph (disjunctive graph).** Nodes = operations (id `j*M+k`). Edge types: (0) job-precedence forward,
(1) job-precedence backward, (2) machine-sharing between all operations needing the same machine (the
unresolved disjunctive arcs). Static weighted-by-feature, heterogeneous (3 relation types), directed for
precedence and symmetric for machine edges. The *structure* is fixed per instance; the *node features* change as
scheduling decisions are made.

**Node features (9, scale-free, normalised by the trivial lower bound L0):** scheduled flag, eligible flag,
processing time / p_max, estimated completion time, remaining work of the job, remaining work on the
operation's machine, position in job, machine free time, job ready time.

**MDP.**
* *Action:* choose a job; its next operation is appended to its machine at `max(job_ready, machine_ready)`.
  Only next-operations are eligible, so precedence holds by construction; appending keeps machines conflict-free;
  finished jobs are masked. Invalid actions are therefore impossible for the policy (and raise if forced).
  Any semi-active schedule, including an optimal one, is reachable.
* *Reward:* `(LB_before − LB_after) / L0`, where LB is a makespan lower bound (every job chain started at the earliest
  feasible time of its next operation). It is dense, ≤ 0 without noise, and the undiscounted return equals
  `(LB_initial − makespan)/L0`. γ = 1.
* *Termination:* all operations scheduled. *Transitions:* deterministic (optionally noisy realised durations).
* *Environment type:* synthetic simulator (random Taillard-style instances) plus public benchmark instances.

**Model.** Input MLP → 3 × relational GNN layers (per-relation linear maps, *mean* aggregation, residual,
LayerNorm; mean aggregation keeps activations size-independent so policies transfer to larger instances) → pointer actor
(score of each eligible operation from its embedding + graph mean embedding) and critic (mean+max pooled embedding).

**Dynamic aspect currently implemented:** `--noise σ` makes realised durations `p·(1+σ·N(0,1))` while the agent
only sees nominal values (all methods get identical realisations). This is a *robustness* test, not yet full dynamic scheduling.

## 4. Experiments (mapping to assignment Section 3.2–3.3)

| Requirement | Where |
|---|---|
| Classical baselines | `fifo spt mwkr cr random` (non-delay dispatching) and `cpsat` (strong reference / optimum on small cases) |
| RL without GNN | `configs/ppo_mlp.yaml` – same PPO, features, head, budget; node-wise MLP, no message passing |
| GNN without RL | `configs/imitation_gnn.yaml` – same encoder trained by supervised imitation of CP-SAT schedules |
| Proposed | `configs/ppo_gnn.yaml` |
| Ablation | `configs/ppo_gnn_no_machine_edges.yaml` (and MLP vs GNN) |
| Generalization | train on 6×6–10×10, test on unseen 15×15, 20×20, 6×10 and benchmarks (ft10, la16, ta01, …) |
| Robustness | duration noise σ ∈ {0.1, 0.2, 0.3} |
| Seeds / statistics | 5 training seeds; table reports mean and std **across seeds** |
| Runtime | per-instance wall-clock in every result row; training time in `runs/*/seed*/metrics.csv` |
| Splits | train = fresh instances each update; validation seeds 10000+; test seeds 20000+; benchmarks never used for tuning |

Metrics: makespan, `makespan/L0`, gap (%) to the best CP-SAT makespan (note CP-SAT may not prove optimality for
large instances within its time limit – then the gap is to "best found"), feasibility rate (every schedule is re-checked by
`checker.py`), runtime.

**Fairness notes.** Learned methods share the same instance stream, PPO budget, model size and feature set.
Dispatching rules are run in non-delay mode (competition among operations that can start earliest), which is how they
are normally defined. CR uses *synthetic* due dates (1.5 × job processing time) because makespan benchmarks have none.
If you tune hyper-parameters for the GNN, give the baselines comparable effort and document it.

## 5. Reproducibility and responsible-research statement

* Seeds are set for Python / NumPy / PyTorch; GPU non-determinism may still cause tiny differences.
* Benchmark files are downloaded, not redistributed; check each source's terms (`data/README.md`).
* **Reused ideas / sources (verify bibliographic details before citing):**
  Zhang et al., *Learning to Dispatch for Job Shop Scheduling via Deep Reinforcement Learning*, NeurIPS 2020 (disjunctive-graph + GNN + PPO idea);
  Schulman et al., *Proximal Policy Optimization Algorithms*, 2017; Schulman et al., *GAE*, 2016;
  Giffler & Thompson 1960 and Taillard 1993 (benchmarks/rules); Fisher & Thompson 1963 (ft06/ft10/ft20);
  OR-Tools CP-SAT (Google); JSPLIB (T. Yamada's benchmark collection repository, `tamy0612/JSPLIB`).
  The code here is a from-scratch implementation (no code copied from those papers' repositories).
* **AI assistance:** the initial code scaffold of this repository (environment, baselines, model, PPO, scripts, tests,
  documentation) was generated with the assistance of Claude (Anthropic). Replace this sentence with an accurate,
  specific statement of what you wrote, reviewed, changed and verified yourselves, as the assignment requires.
* **Novelty:** GNN + PPO on a disjunctive graph is an existing approach – do **not** present it as new. A defensible
  contribution would be your disruption protocol / recovery-time analysis, a representation change, or a documented
  generalization study, stated precisely in the report.

## 6. Roadmap

1. Run the static study and look at the results honestly (negative results are fine).
2. Dynamic extension: machine breakdowns and urgent-job arrivals in `env.py` (events change `mach_ready` / insert new job nodes),
   recovery-time metric, re-evaluate all baselines under the same disruption scripts. Keep the static pipeline passing its tests.
3. Optional: insertion-based placement, larger-instance training, hyper-parameter search with a shared budget for all methods.

## 7. Known limitations

* Append-style placement (no insertion into machine idle gaps) – complete for semi-active schedules but a design choice to state.
* Machine edges are static (not re-oriented as operations get sequenced); the `scheduled` flag and machine features carry that information.
* The graph is re-featurised every step in NumPy; fine for ≤ 20×20 but not optimised for very large instances.
* Pure-PyTorch message passing (no PyTorch Geometric dependency) – easy to swap in PyG layers if the course requires it.
