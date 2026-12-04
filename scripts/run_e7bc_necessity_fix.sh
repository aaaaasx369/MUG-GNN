#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/doralin/MUG-GNN

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f .venv-drl/bin/activate ]; then
    source .venv-drl/bin/activate
fi

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=4

echo "========== NECESSITY REPAIR START =========="

python -u scripts/83_mug_e7bc_necessity_compact.py \
    --out results/mug_e7bc \
    --seeds 1109,1117,1123,1139,1151 \
    --ood-families 360 \
    --silent-rate 0.30

echo "[ALL NECESSITY EXPERIMENTS COMPLETE]"
