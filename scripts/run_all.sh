#!/usr/bin/env bash
# Full experiment suite (5 seeds). Expect several hours on a laptop CPU; use a GPU for training if available.
# Usage: bash scripts/run_all.sh            (set SEEDS="0 1" for a quicker pass)
set -euo pipefail
SEEDS=${SEEDS:-"0 1 2 3 4"}
mkdir -p results

echo "== 1. training (identical budget for every learned method) =="
for s in $SEEDS; do
  for cfg in ppo_gnn ppo_mlp ppo_gnn_no_machine_edges; do
    python scripts/train.py --config configs/$cfg.yaml --seed "$s"
  done
  python scripts/train_imitation.py --config configs/imitation_gnn.yaml --seed "$s"
done

CKPTS=""
for s in $SEEDS; do
  for n in ppo_gnn ppo_mlp ppo_gnn_no_machine_edges imitation_gnn; do
    CKPTS="$CKPTS $n=runs/$n/seed$s/best.pt"
  done
done

echo "== 2. benchmark data (optional, needs internet) =="
python scripts/download_benchmarks.py --names ft10 la16 la21 abz5 ta01 ta11 || echo "download skipped"

evaluate () {  # name  set  cpsat_time  [extra args]
  local name=$1 set=$2 tl=$3; shift 3
  python scripts/evaluate.py --set "$set" --methods fifo spt mwkr cr random cpsat --cpsat-time "$tl" \
      --ckpt $CKPTS --out "results/$name.json" "$@"
}

echo "== 3. evaluation =="
evaluate in_dist_10x10   "random:10x10:50:20000" 10          # in-distribution test set
evaluate gen_15x15       "random:15x15:30:20001" 30          # unseen size
evaluate gen_20x20       "random:20x20:20:20002" 60          # unseen size
evaluate gen_6x10        "random:6x10:30:20003"  10          # unseen aspect ratio
for sigma in 0.1 0.2 0.3; do                                   # robustness: processing-time noise
  python scripts/evaluate.py --set "random:10x10:50:20000" --methods fifo spt mwkr cr random \
      --ckpt $CKPTS --noise "$sigma" --out "results/noise_${sigma}.json"
done
if ls data/benchmarks/*.txt >/dev/null 2>&1; then
  evaluate benchmarks "glob:data/benchmarks/*.txt" 60
fi

echo "== 4. tables + figures =="
python scripts/aggregate_results.py results/*.json --csv results/summary_table.csv | tee results/summary_table.md
python scripts/plot_results.py --runs runs --table results/summary_table.csv --out results
