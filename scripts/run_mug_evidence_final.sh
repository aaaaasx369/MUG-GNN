#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/doralin/MUG-GNN
source .venv/bin/activate

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

echo "=========================================="
echo "MUG-GNN — EVIDENCE VALIDATED FINAL"
echo "=========================================="

python -u scripts/93_mug_evidence_validated.py \
    --out results/mug_evidence_final \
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
    --edge-weight 0.30 \
    --aug-weight 0.50 \
    --consistency-weight 0.10 \
    --compare-frozen \
    --device auto

echo "[ALL EVIDENCE-VALIDATED EXPERIMENTS COMPLETE]"
