#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p results
rm -f results/trove_e7s.exit_code

on_exit() {
    status=$?
    echo "$status" > results/trove_e7s.exit_code
    echo "[EXIT CODE] $status" >> results/trove_e7s_run.log
}

trap on_exit EXIT

python -u scripts/40_trove_e7s_multi_parent.py \
    --nli \
    --exploratory-test \
    > results/trove_e7s_run.log 2>&1
