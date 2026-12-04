#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f .venv-drl/bin/activate ]; then
    source .venv-drl/bin/activate
else
    echo "ERROR: Python environment not found"
    exit 1
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

python -u scripts/69_mug_e7ap_learned_reasoning.py \
    --data-dir results/mug_e7ao/data \
    --out results/mug_e7ap \
    --seed 1109 \
    --epochs 25 \
    --batch 48 \
    --lr 0.0015 \
    --device cpu
