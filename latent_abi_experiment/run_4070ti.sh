#!/usr/bin/env bash
set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
#python experiment.py --regime all --profile quick --amp auto --device cuda --out runs/latent_abi_quick
python experiment.py --regime all --profile full --amp auto --device cuda --out runs/latent_abi_full
