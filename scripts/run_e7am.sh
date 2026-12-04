#!/usr/bin/env bash
set -Eeuo pipefail

cd ~/MUG-GNN

python -u scripts/66_mug_e7am_v7_generator.py \
    --families 300 \
    --seed 1109 \
    --out results/mug_e7am/data
