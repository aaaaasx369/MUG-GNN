#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p results
rm -f results/mug_e7yz.exit_code

on_exit() {
    status=$?
    printf '%s\n' "$status" > results/mug_e7yz.exit_code
    echo "[EXIT CODE] $status" >> results/mug_e7yz_run.log
}
trap on_exit EXIT

{
    echo "========== E7-Y START =========="

    python -u scripts/52_mug_e7y_semantic_audit.py

    echo "========== E7-Z START =========="

    python -u scripts/53_mug_e7z_multi_origin_softedge.py \
        --seeds 11 22 33 44 55

    echo "========== E7-YZ REPORT =========="

    python -u scripts/54_mug_e7yz_final_report.py

    echo "[DONE] E7-YZ ALL COMPLETED SUCCESSFULLY"

} > results/mug_e7yz_run.log 2>&1
