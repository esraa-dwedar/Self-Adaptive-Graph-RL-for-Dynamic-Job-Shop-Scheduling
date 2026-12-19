#!/usr/bin/env bash
# Full experiment suite (5 seeds). Resumable: finished training runs are skipped on re-run.
# Usage: SEEDS="0 1 2 3 4" bash scripts/run_all.sh
set -euo pipefail
SEEDS=${SEEDS:-"0 1 2 3 4"}
mkdir -p results

echo "== 1. training (identical budget for every learned method) =="
for s in $SEEDS; do
  for cfg in ppo_gnn ppo_mlp ppo_gnn_no_machine_edges; do
    if [ ! -f runs/$cfg/seed$s/last.pt ]; then
      python scripts/train.py --config configs/$cfg.yaml --seed "$s"
    fi
  done
  if [ ! -f runs/imitation_gnn/seed$s/DONE ]; then
    python scripts/train_imitation.py --config configs/imitation_gnn.yaml --seed "$s"
    touch runs/imitation_gnn/seed$s/DONE
  fi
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
evaluate in_dist_10x10   "random:10x10:50:20000" 10
evaluate gen_15x15       "random:15x15:30:20001" 30
evaluate gen_20x20       "random:20x20:20:20002" 60
evaluate gen_6x10        "random:6x10:30:20003"  10
for sigma in 0.1 0.2 0.3; do
  python scripts/evaluate.py --set "random:10x10:50:20000" --methods fifo spt mwkr cr random \
      --ckpt $CKPTS --noise "$sigma" --out "results/noise_${sigma}.json"
done
if ls data/benchmarks/*.txt >/dev/null 2>&1; then
  evaluate benchmarks "glob:data/benchmarks/*.txt" 60
fi

echo "== 4. tables + figures =="
python scripts/aggregate_results.py results/*.json --csv results/summary_table.csv | tee results/summary_table.md
python scripts/plot_results.py --runs runs --table results/summary_table.csv --out results