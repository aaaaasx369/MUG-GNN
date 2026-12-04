#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/doralin/MUG-GNN

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f .venv-drl/bin/activate ]; then
    source .venv-drl/bin/activate
else
    echo "[ERROR] Virtual environment missing"
    exit 1
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -u scripts/77_mug_e7ay_reliability.py \
    --out results/mug_e7ay \
    --seeds 1109,1117,1123,1139,1151 \
    --ood-families 45 \
    --silent-rate 0.30 \
    --alpha 0.10 \
    --target-risk 0.10
