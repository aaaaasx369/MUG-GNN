#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f .venv-drl/bin/activate ]; then
    source .venv-drl/bin/activate
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -u scripts/65_mug_e7ak_shortcut_audit.py \
    --seed 11 \
    --data-dir results/mug_e7aabc/data \
    --out results/mug_e7ak
