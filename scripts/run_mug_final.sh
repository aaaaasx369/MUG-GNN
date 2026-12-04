#!/usr/bin/env bash
set -Eeuo pipefail

cd /home/doralin/MUG-GNN

if [ -f .venv/bin/activate ]; then
    source .venv/bin/activate
elif [ -f .venv-drl/bin/activate ]; then
    source .venv-drl/bin/activate
else
    echo "[ERROR] Python virtual environment missing"
    exit 1
fi

export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false

mkdir -p results/mug_final

echo "======================================="
echo "MUG-GNN FINAL — END-TO-END EXPERIMENT"
echo "======================================="

python -u scripts/90_mug_final.py \
    --out results/mug_final \
    --seeds 1109,1117,1123,1139,1151 \
    --epochs 20 \
    --patience 5 \
    --hidden 64 \
    --layers 3 \
    --lr 0.001 \
    --ood-families 110 \
    --max-nodes 512 \
    --max-origins 5 \
    --silent-rate 0.30 \
    --device auto

echo "[ALL FINAL EXPERIMENTS COMPLETE]"
