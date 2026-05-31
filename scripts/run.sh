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

export BATCH_SIZE="${BATCH_SIZE:-16}"
export MODEL_DIM="${MODEL_DIM:-64}"
export ITERS="${ITERS:-5}"

rm -f scoring/scores.json

run_case() {
  local name="$1"
  local max_disp="$2"
  local steps="$3"
  local train_samples="$4"
  local zero_exp="$5"
  local ablation_exp="$6"

  export DATA_DIR="data/${name}"
  export OUTPUTS_DIR="outputs/${name}"
  export TRAIN_SAMPLES="${train_samples}"
  export VAL_SAMPLES="${VAL_SAMPLES:-64}"
  export IMAGE_SIZE="${IMAGE_SIZE:-64}"
  export MAX_DISP="${max_disp}"
  export STEPS="${steps}"
  export ZERO_SHOT_EXPERIMENT="${zero_exp}"
  export ABLATION_EXPERIMENT="${ablation_exp}"
  export EVAL_MERGE=1

  bash scripts/reproduce.sh
}

run_case synthetic_flow 4 1200 512 synthetic_zero_shot warping_ablation
run_case synthetic_flow_hard 6 1500 768 synthetic_hard_zero_shot synthetic_hard_warping_ablation

python validate.py --compare
