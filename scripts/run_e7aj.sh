#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f .venv-drl/bin/activate ]; then
    source .venv-drl/bin/activate
else
    echo "ERROR: Python virtual environment not found"
    exit 1
fi

export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

mkdir -p results/mug_e7aj

python -u scripts/64_mug_e7aj_graph_necessity.py \
    --data-dir results/mug_e7aabc/data \
    --out results/mug_e7aj \
    --seed 11 \
    --corruption 0.25 0.50 0.75
