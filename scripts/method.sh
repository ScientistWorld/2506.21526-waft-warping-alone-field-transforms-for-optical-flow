#!/bin/bash
# Train one seed of the reproduced method (compact WAFT) with the reference
# recipe and budget (20k steps x batch 32 on the on-the-fly layered stream) and
# write its predictions for the public validation and test images.
#
#   SEED=0 MODELS_DIR=tmp/models bash scripts/method.sh   -> tmp/models/ref_seed0/
# Resumable: an interrupted run continues from its checkpoint.
set -euo pipefail
cd "$(dirname "$0")/.."
SEED="${SEED:-0}"
MODELS_DIR="${MODELS_DIR:-tmp/models}"
python method/train_mini_waft.py --seed "${SEED}" \
  --output-dir "${MODELS_DIR}/ref_seed${SEED}" --method-name "ref_seed${SEED}" "$@"
