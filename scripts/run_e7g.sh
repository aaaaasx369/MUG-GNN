#!/usr/bin/env bash
cd ~/MUG-GNN || exit 1
source .venv/bin/activate

set -o pipefail

rm -f results/trove_e7g.exit_code

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=4
export MKL_NUM_THREADS=4

python -u scripts/31_trove_graph_ablation.py \
  2>&1 | tee results/trove_e7g_run.log

status=${PIPESTATUS[0]}

echo "$status" > results/trove_e7g.exit_code
echo "[EXIT CODE] $status"

exit "$status"
