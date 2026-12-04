#!/usr/bin/env bash

cd ~/MUG-GNN || exit 1
source .venv/bin/activate || exit 1

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=4

rm -f results/trove_e7i.exit_code

python -u scripts/33_trove_graph_diagnostics.py > results/trove_e7i_run.log 2>&1

status=$?

echo "$status" > results/trove_e7i.exit_code
echo "[EXIT CODE] $status" >> results/trove_e7i_run.log

exit "$status"
