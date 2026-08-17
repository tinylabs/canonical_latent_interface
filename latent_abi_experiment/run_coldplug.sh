#!/usr/bin/env bash
set -euo pipefail

# Usage:
#   ./run_coldplug.sh [historical_abi_checkpoint] [output_dir] [architecture]
#
# Example:
#   ./run_coldplug.sh runs/latent_abi_full/abi.pt runs/coldplug_gru gru
#
# Each stage is a separate Python process. The training process receives only
# abi_spec.pt, never the historical checkpoint.

CKPT="${1:-runs/latent_abi_full/abi.pt}"
OUT="${2:-runs/coldplug_gru}"
ARCH="${3:-gru}"
SEED="${COLDPLUG_SEED:-17007}"

mkdir -p "$OUT"

python coldplug_test.py export-spec \
  --checkpoint "$CKPT" \
  --out "$OUT/abi_spec.pt"

python coldplug_test.py train \
  --spec "$OUT/abi_spec.pt" \
  --out "$OUT/r_new.pt" \
  --arch "$ARCH" \
  --seed "$SEED" \
  --device cuda \
  --amp auto

python coldplug_test.py eval \
  --checkpoint "$CKPT" \
  --reasoner "$OUT/r_new.pt" \
  --out "$OUT/results.json" \
  --device cuda \
  --amp auto
