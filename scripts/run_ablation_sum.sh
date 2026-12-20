#!/usr/bin/env bash
# EXPLORATORY follow-up: GNN with SUM aggregation on the REDUCED feature set (5 seeds).
# ADDITIVE: writes runs/ppo_gnn_reduced_sum/, results/abl2_*.json, results/summary_table_ablation_sum.*
# Resumable. Run from Git Bash:   SEEDS="0 1 2 3 4" bash scripts/run_ablation_sum.sh 2>&1 | tee -a results/run_ablation_sum.log
set -euo pipefail
SEEDS=${SEEDS:-"0 1 2 3 4"}
cfg=ppo_gnn_reduced_sum

echo "== 1. training =="
for s in $SEEDS; do
  if [ ! -f runs/$cfg/seed$s/last.pt ]; then
    python scripts/train.py --config configs/$cfg.yaml --seed "$s"
  fi
done

CKPTS=""
for s in $SEEDS; do CKPTS="$CKPTS $cfg=runs/$cfg/seed$s/best.pt"; done

echo "== 2. evaluation (same instance sets/seeds as before; rules and CP-SAT are not re-run) =="
python scripts/evaluate.py --set "random:10x10:50:20000" --ckpt $CKPTS --out results/abl2_in_dist_10x10.json
python scripts/evaluate.py --set "random:15x15:30:20001" --ckpt $CKPTS --out results/abl2_gen_15x15.json
python scripts/evaluate.py --set "random:20x20:20:20002" --ckpt $CKPTS --out results/abl2_gen_20x20.json
python scripts/evaluate.py --set "random:6x10:30:20003"  --ckpt $CKPTS --out results/abl2_gen_6x10.json
for sigma in 0.1 0.2 0.3; do
  python scripts/evaluate.py --set "random:10x10:50:20000" --ckpt $CKPTS --noise "$sigma" --out "results/abl2_noise_${sigma}.json"
done
if ls data/benchmarks/*.txt >/dev/null 2>&1; then
  python scripts/evaluate.py --set "glob:data/benchmarks/*.txt" --ckpt $CKPTS --out results/abl2_benchmarks.json
fi

echo "== 3. combined table (main + reduced-feature ablation + sum-aggregation) -> NEW files =="
python scripts/aggregate_results.py results/in_dist_10x10.json results/gen_15x15.json results/gen_20x20.json \
  results/gen_6x10.json results/noise_0.1.json results/noise_0.2.json results/noise_0.3.json results/benchmarks.json \
  results/abl_*.json results/abl2_*.json --csv results/summary_table_ablation_sum.csv > results/summary_table_ablation_sum.md
echo "done -> results/summary_table_ablation_sum.md  (view with: python scripts/show_ablation.py results/summary_table_ablation_sum.csv)"
