#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p results
rm -f results/mug_e7t.exit_code

on_exit() {
    status=$?
    echo "$status" > results/mug_e7t.exit_code
    echo "[PIPELINE EXIT CODE] $status"
}

trap on_exit EXIT

echo "[START] E7-T1 Cardinality / Set Head"

python -u scripts/43_e7t_cardinality_head_audit.py \
    > results/mug_e7t1_run.log 2>&1

echo "[DONE] E7-T1"

echo "[START] E7-T2 V5 Provenance"

python -u scripts/44_e7t_v5_provenance_benchmark.py \
    > results/mug_e7t2_run.log 2>&1

echo "[DONE] E7-T2"
echo "[DONE] E7-T pipeline"
