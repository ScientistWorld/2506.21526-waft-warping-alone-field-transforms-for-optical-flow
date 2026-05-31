#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

DATA_DIR="${DATA_DIR:-data/synthetic_flow}"
OUTPUTS_DIR="${OUTPUTS_DIR:-outputs}"

python data/synthetic_flow.py \
  --output-dir "${DATA_DIR}" \
  --train "${TRAIN_SAMPLES:-256}" \
  --val "${VAL_SAMPLES:-64}" \
  --size "${IMAGE_SIZE:-64}" \
  --max-disp "${MAX_DISP:-8}" \
  --seed 123

python method/train_mini_waft.py \
  --data-dir "${DATA_DIR}" \
  --output-dir "${OUTPUTS_DIR}/waft" \
  --steps "${STEPS:-700}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --dim "${MODEL_DIM:-64}" \
  --iters "${ITERS:-5}" \
  --seed 7

bash scripts/evaluate.sh
