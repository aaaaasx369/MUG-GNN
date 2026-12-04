#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN
source .venv/bin/activate

export TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=3
export MKL_NUM_THREADS=3
export PYTHONUNBUFFERED=1

mkdir -p results/mug_e7ag

LOG="results/mug_e7ag_run.log"
EXIT="results/mug_e7ag.exit_code"

rm -f "$EXIT"

on_exit() {
    code=$?
    echo "$code" > "$EXIT"
    echo "[EXIT CODE] $code" >> "$LOG"
}

trap on_exit EXIT

echo "[START] E7-AG Full Experiment" > "$LOG"

python -u scripts/61_mug_e7ag_full.py \
    --data-dir results/mug_e7aabc/data \
    --out results/mug_e7ag \
    --seeds 11 22 33 \
    --nli-model cross-encoder/nli-distilroberta-base \
    --batch 16 \
    --bootstrap 1000 \
    >> "$LOG" 2>&1

echo "[DONE] E7-AG finished successfully" >> "$LOG"
