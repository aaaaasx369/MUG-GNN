#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/doralin/MUG-GNN

source .venv/bin/activate

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

mkdir -p results/mug_robust_final

echo "=========================================="
echo "MUG-GNN CORRUPTION-ROBUST FINAL"
echo "=========================================="

python -u scripts/92_mug_corruption_robust.py \
    --out results/mug_robust_final \
    --baseline results/mug_mixed_final/predictions.csv \
    --seeds 1109,1117,1123,1139,1151 \
    --multi-families 240 \
    --ood-families 110 \
    --epochs 20 \
    --patience 5 \
    --hidden 64 \
    --layers 3 \
    --lr 0.001 \
    --max-nodes 512 \
    --max-origins 5 \
    --silent-rate 0.30 \
    --aug-weight 0.5 \
    --consistency-weight 0.10 \
    --device auto

echo "[ALL ROBUST EXPERIMENTS COMPLETE]"
