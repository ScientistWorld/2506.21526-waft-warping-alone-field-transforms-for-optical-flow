#!/bin/bash
# Run a baseline method from the paper.
#
# Baselines are simple reference methods the paper compares against. 
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin — 
# just enough to validate that the evaluation pipeline works 
# and provide a reference point. You can decide to expand more baselines later.
# Each baseline must be actually run and scored through evaluate.sh
# so the numbers are verified, not self-reported.
# You can decide what this baseline script should do yourself.
#
# Usage:
#   bash scripts/baseline.sh <name>

set -e

cd /home/user

DATA_DIR="${DATA_DIR:-data/synthetic_flow}"
OUTPUTS_DIR="${OUTPUTS_DIR:-outputs}"

python baseline/zero_flow.py --data-dir "${DATA_DIR}" --output-dir "${OUTPUTS_DIR}/zero_flow"
python method/train_mini_waft.py \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUTS_DIR}/no_warp" \
  --steps "${STEPS:-700}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --dim "${MODEL_DIM:-64}" \
  --iters "${ITERS:-5}" \
  --seed 7 \
  --no-warp

bash scripts/evaluate.sh
