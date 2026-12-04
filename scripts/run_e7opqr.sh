#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p results
rm -f results/trove_e7opqr.exit_code

on_exit() {
    status=$?
    echo "$status" > results/trove_e7opqr.exit_code
    echo "[PIPELINE EXIT CODE] $status"
}

trap on_exit EXIT

run_stage() {
    stage="$1"
    shift

    echo "========== START $stage =========="

    python -u "$@" \
      > "results/trove_${stage}_run.log" 2>&1

    echo "0" > "results/trove_${stage}.exit_code"

    echo "[DONE] $stage"
}

run_stage e7o \
    scripts/36_trove_e7o_q_audit.py --stage O

run_stage e7o3 \
    scripts/37_trove_e7o_negative_ablation.py

run_stage e7q \
    scripts/36_trove_e7o_q_audit.py --stage Q

run_stage e7p \
    scripts/38_trove_e7p_semantic.py --seed 11

if [ -f data/processed/mug_v5_temporal_dag_eval.jsonl ]; then
    run_stage e7r \
        scripts/39_mug_e7r_dag_localization.py
else
    echo "[SKIPPED] E7-R: labeled DAG JSONL is not available."
fi

echo "[DONE] E7-O/P/Q/R pipeline"
