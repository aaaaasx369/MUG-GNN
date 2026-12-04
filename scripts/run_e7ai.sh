#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export PYTHONUNBUFFERED=1

mkdir -p results/mug_e7ai

LOG="results/mug_e7ai_run.log"
EXIT="results/mug_e7ai.exit_code"

rm -f "$EXIT"

cleanup() {
    status=$?
    echo "$status" > "$EXIT"
    echo "[EXIT CODE] $status" >> "$LOG"
}

trap cleanup EXIT

echo "[START] E7-AI Graph Signal Identifiability" > "$LOG"

python -u scripts/63_mug_e7ai_graph_signal.py \
    --data-dir results/mug_e7aabc/data \
    --ag-dir results/mug_e7ag \
    --out results/mug_e7ai \
    --seeds 11 22 33 \
    --rates 0 0.25 0.50 0.75 \
    --edge-threshold 0.85 \
    --epsilon 0.1 \
    --bootstrap 1000 \
    >> "$LOG" 2>&1

echo "[DONE] E7-AI completed successfully" >> "$LOG"
