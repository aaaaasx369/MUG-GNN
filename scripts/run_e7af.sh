#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3

mkdir -p results

rm -f results/mug_e7af.exit_code

on_exit() {
    status=$?

    echo "$status" > results/mug_e7af.exit_code

    echo "[EXIT CODE] $status" \
        >> results/mug_e7af_run.log
}

trap on_exit EXIT

echo "[START] E7-AF formal experiment" \
    > results/mug_e7af_run.log

python -u scripts/59_mug_e7af_fixed.py \
    --data-dir results/mug_e7aabc/data \
    --out results/mug_e7af \
    --seeds 11 22 33 \
    --nli \
    >> results/mug_e7af_run.log 2>&1

echo "[DONE] E7-AF completed successfully" \
    >> results/mug_e7af_run.log
