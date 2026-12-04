#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p results
rm -f results/mug_e7w.exit_code

on_exit() {
    status=$?
    echo "$status" > results/mug_e7w.exit_code
    echo "[EXIT CODE] $status" >> results/mug_e7w_run.log
}
trap on_exit EXIT

python -u scripts/49_mug_e7w_fact_level.py \
    --seeds 11 22 33 44 55 \
    > results/mug_e7w_run.log 2>&1
