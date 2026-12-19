#!/usr/bin/env bash
# Extra experiment: GNN vs MLP on the REDUCED feature set (no structural aggregates).
# ADDITIVE: writes only runs/*_reduced/ and results/abl_*.json. The main experiment's files are never touched.
# Resumable. Run from Git Bash:   SEEDS="0 1 2 3 4" bash scripts/run_ablation.sh 2>&1 | tee -a results/run_ablation.log
set -euo pipefail
SEEDS=${SEEDS:-"0 1 2 3 4"}

echo "== 1. training =="
for s in $SEEDS; do
  for cfg in ppo_gnn_reduced ppo_mlp_reduced; do
    if [ ! -f runs/$cfg/seed$s/last.pt ]; then
      python scripts/train.py --config configs/$cfg.yaml --seed "$s"
    fi
  done
done

CKPTS=""
for s in $SEEDS; do
  for n in ppo_gnn_reduced ppo_mlp_reduced; do
    CKPTS="$CKPTS $n=runs/$n/seed$s/best.pt"
  done
done

echo "== 2. evaluation (same instance sets and seeds as the main experiment; CP-SAT/rules are NOT re-run) =="
python scripts/evaluate.py --set "random:10x10:50:20000" --ckpt $CKPTS --out results/abl_in_dist_10x10.json
python scripts/evaluate.py --set "random:15x15:30:20001" --ckpt $CKPTS --out results/abl_gen_15x15.json
python scripts/evaluate.py --set "random:20x20:20:20002" --ckpt $CKPTS --out results/abl_gen_20x20.json
python scripts/evaluate.py --set "random:6x10:30:20003"  --ckpt $CKPTS --out results/abl_gen_6x10.json
for sigma in 0.1 0.2 0.3; do
  python scripts/evaluate.py --set "random:10x10:50:20000" --ckpt $CKPTS --noise "$sigma" --out "results/abl_noise_${sigma}.json"
done
if ls data/benchmarks/*.txt >/dev/null 2>&1; then
  python scripts/evaluate.py --set "glob:data/benchmarks/*.txt" --ckpt $CKPTS --out results/abl_benchmarks.json
fi

echo "== 3. combined table (main experiment + ablation) -> new files, nothing overwritten =="
python scripts/aggregate_results.py results/in_dist_10x10.json results/gen_15x15.json results/gen_20x20.json \
  results/gen_6x10.json results/noise_0.1.json results/noise_0.2.json results/noise_0.3.json results/benchmarks.json \
  results/abl_*.json --csv results/summary_table_ablation.csv > results/summary_table_ablation.md
echo "done -> results/summary_table_ablation.md"
