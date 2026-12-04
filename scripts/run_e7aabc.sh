#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2

mkdir -p results

rm -f results/mug_e7aabc.exit_code

on_exit() {
    status=$?
    echo "$status" > results/mug_e7aabc.exit_code
    echo "[EXIT CODE] $status" >> results/mug_e7aabc_run.log
}

trap on_exit EXIT

python -u scripts/55_mug_e7aabc_full.py \
    --out results/mug_e7aabc \
    --train 360 \
    --val 90 \
    --test 90 \
    --seeds 11 22 33 \
    > results/mug_e7aabc_run.log 2>&1
