#!/usr/bin/env bash
set -Eeuo pipefail
cd ~/MUG-GNN
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=3 MKL_NUM_THREADS=3
mkdir -p results
rm -f results/mug_e7adae.exit_code
on_exit() { s=$?; echo "$s" > results/mug_e7adae.exit_code; echo "[EXIT CODE] $s" >> results/mug_e7adae_run.log; }
trap on_exit EXIT
python -u scripts/56_mug_e7adae.py --data-dir results/mug_e7aabc/data --out results/mug_e7adae --seeds 11 22 33 --nli > results/mug_e7adae_run.log 2>&1
