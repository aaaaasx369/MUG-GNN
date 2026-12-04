#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f .venv-drl/bin/activate ]; then
    source .venv-drl/bin/activate
else
    echo "ERROR: No virtual environment found"
    exit 1
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

echo "========== E7-AQ TRAINING =========="

python -u scripts/70_mug_e7aq_full.py \
    --data-dir results/mug_e7ao/data \
    --out results/mug_e7aq \
    --seed 1109 \
    --epochs 25 \
    --batch 48 \
    --device cpu \
    --target-risk 0.15

echo ""
echo "========== E7-AQ EXTENDED EVALUATION =========="

python -u scripts/71_mug_e7aq_audit.py

echo ""
echo "[PIPELINE SUCCESS] E7-AQ"
