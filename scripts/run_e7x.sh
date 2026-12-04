#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p results

rm -f results/mug_e7x.exit_code

on_exit() {
    status=$?

    echo "$status" > results/mug_e7x.exit_code

    echo "[EXIT CODE] $status" \
        >> results/mug_e7x_run.log
}

trap on_exit EXIT

python -u scripts/51_mug_e7x_leakage_selective.py \
    --seeds 11 22 33 44 55 \
    > results/mug_e7x_run.log 2>&1
