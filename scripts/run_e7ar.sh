#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f .venv-drl/bin/activate ]; then
    source .venv-drl/bin/activate
else
    echo "ERROR: Virtual environment not found"
    exit 1
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -u scripts/72_mug_e7ar_reliability.py \
    --data-dir results/mug_e7ao/data \
    --out results/mug_e7ar \
    --seed 1109 \
    --silent-rate 0.30 \
    --target-risk 0.10
