#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN

python -u scripts/68_mug_e7ao_v71.py \
    --families 300 \
    --seed 1109 \
    --out results/mug_e7ao/data
