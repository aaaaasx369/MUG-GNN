#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p results
rm -f results/mug_e7v3.exit_code

on_exit() {
    status=$?
    echo "$status" > results/mug_e7v3.exit_code
    echo "[EXIT CODE] $status" >> results/mug_e7v3_run.log
}
trap on_exit EXIT

python -u scripts/48_mug_e7v3_fair_ablation.py \
    > results/mug_e7v3_run.log 2>&1
