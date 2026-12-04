#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/doralin/MUG-GNN

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f .venv-drl/bin/activate ]; then
    source .venv-drl/bin/activate
else
    echo "[ERROR] Python virtual environment not found"
    exit 1
fi

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

python -u scripts/76_mug_e7ax_shortcut_audit.py \
    --out results/mug_e7ax \
    --seeds 1109,1117,1123,1139,1151 \
    --corruptions 0.10,0.30,0.50,0.70 \
    --silent-rate 0.30 \
    --min-missing-recall 0.85
