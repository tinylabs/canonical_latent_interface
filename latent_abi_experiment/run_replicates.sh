#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
mkdir -p runs/replicates
for seed in 7 17 29; do
  python experiment.py --regime all --profile quick --amp auto --device cuda --seed "$seed" --out "runs/replicates/seed_${seed}"
done
python aggregate.py \
  runs/replicates/seed_7/results.json \
  runs/replicates/seed_17/results.json \
  runs/replicates/seed_29/results.json | tee runs/replicates/aggregate.csv
