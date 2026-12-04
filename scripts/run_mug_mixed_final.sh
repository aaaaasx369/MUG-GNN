#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/doralin/MUG-GNN

source .venv/bin/activate

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=4

mkdir -p results/mug_mixed_final

echo "======================================"
echo "MUG-GNN MIXED-ORIGIN FINAL"
echo "======================================"

python -u scripts/91_mug_mixed_final.py \
    --out results/mug_mixed_final \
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
    --device auto

echo "[ALL MIXED-ORIGIN EXPERIMENTS COMPLETE]"
