#!/bin/bash
# Example job script submitted via the end-of-turn YAML block.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e

cd /home/user

export TRAIN_SAMPLES="${TRAIN_SAMPLES:-512}"
export VAL_SAMPLES="${VAL_SAMPLES:-64}"
export IMAGE_SIZE="${IMAGE_SIZE:-64}"
export MAX_DISP="${MAX_DISP:-4}"
export STEPS="${STEPS:-1200}"
export BATCH_SIZE="${BATCH_SIZE:-16}"
export MODEL_DIM="${MODEL_DIM:-64}"
export ITERS="${ITERS:-5}"

bash scripts/reproduce.sh
python validate.py --compare
