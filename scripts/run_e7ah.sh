#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export PYTHONUNBUFFERED=1

mkdir -p results/mug_e7ah

LOG="results/mug_e7ah_run.log"
EXIT="results/mug_e7ah.exit_code"

rm -f "$EXIT"

cleanup() {
    status=$?
    echo "$status" > "$EXIT"
    echo "[EXIT CODE] $status" >> "$LOG"
}
trap cleanup EXIT

echo "[START] E7-AH" > "$LOG"

python -u scripts/62_mug_e7ah_full.py \
    --data-dir results/mug_e7aabc/data \
    --ag-dir results/mug_e7ag \
    --out results/mug_e7ah \
    --seeds 11 22 33 \
    --bootstrap 1000 \
    --epsilon 0.1 \
    --edge-t 0.85 \
    >> "$LOG" 2>&1

echo "[DONE] E7-AH completed successfully" \
    >> "$LOG"
