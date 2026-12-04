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

mkdir -p results/mug_e7bc

echo "=================================="
echo "E7-BC MAIN"
echo "=================================="

python -u scripts/81_mug_e7bc_single_gate.py \
    --out results/mug_e7bc \
    --seeds 1109,1117,1123,1139,1151 \
    --ood-families 360 \
    --silent-rate 0.30 \
    --target-risk 0.10 \
    --risk-delta 0.05 \
    --alpha 0.10

echo "=================================="
echo "E7-BC GRAPH NECESSITY"
echo "=================================="

python -u scripts/82_mug_e7bc_necessity.py \
    --out results/mug_e7bc \
    --seeds 1109,1117,1123,1139,1151 \
    --ood-families 360 \
    --silent-rate 0.30

echo "[ALL EXPERIMENTS COMPLETE]"
