#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p results

rm -f results/trove_e7jklm.exit_code

run_stage() {
    local stage="$1"
    shift

    echo ""
    echo "========================================"
    echo "START: $stage"
    echo "========================================"

    python -u scripts/34_trove_set_reasoner_pipeline.py \
        "$@" \
        > "results/trove_${stage}_run.log" 2>&1

    echo "0" > "results/trove_${stage}.exit_code"
    echo "[SUCCESS] $stage"
}

on_exit() {
    local status=$?
    echo "$status" > results/trove_e7jklm.exit_code
    echo "[PIPELINE EXIT CODE] $status"
}

trap on_exit EXIT

run_stage e7j --stage J
run_stage e7k --stage K
run_stage e7l_nli --stage nli
run_stage e7l --stage L --nli
run_stage e7m --stage M
run_stage e7m_train --stage M_train

echo ""
echo "[DONE] E7-J/K/L/M pipeline completed"
