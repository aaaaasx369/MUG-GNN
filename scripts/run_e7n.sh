#!/usr/bin/env bash

cd ~/MUG-GNN || exit 1
source .venv/bin/activate || exit 1

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

mkdir -p results
rm -f results/trove_e7n.exit_code

python -u scripts/35_trove_hard_negative_sets.py \
    > results/trove_e7n_run.log 2>&1

status=$?

echo "$status" > results/trove_e7n.exit_code
echo "[EXIT CODE] $status" >> results/trove_e7n_run.log

exit "$status"
