#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

python data/synthetic_flow.py \
  --output-dir data/synthetic_flow \
  --train "${TRAIN_SAMPLES:-256}" \
  --val "${VAL_SAMPLES:-64}" \
  --size "${IMAGE_SIZE:-64}" \
  --max-disp "${MAX_DISP:-8}" \
  --seed 123

python method/train_mini_waft.py \
  --data-dir data/synthetic_flow \
  --output-dir outputs/waft \
  --steps "${STEPS:-700}" \
  --batch-size "${BATCH_SIZE:-16}" \
  --dim "${MODEL_DIM:-64}" \
  --iters "${ITERS:-5}" \
  --seed 7

bash scripts/evaluate.sh
