#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction — 
# You do not need to run this, but keep this in good shape
# so other agents can easily run a full loop of reproduction and get the paper's numbers.

set -e

cd /home/user

run_single_case() {
  OUTPUTS_DIR="${OUTPUTS_DIR:-outputs}"
  rm -rf "${OUTPUTS_DIR}/waft" "${OUTPUTS_DIR}/no_warp" "${OUTPUTS_DIR}/zero_flow"
  bash scripts/method.sh
  bash scripts/baseline.sh
  bash scripts/evaluate.sh
}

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

  run_single_case
}

if [ -n "${DATA_DIR:-}" ] || [ -n "${OUTPUTS_DIR:-}" ]; then
  run_single_case
else
  rm -f scoring/scores.json
  export BATCH_SIZE="${BATCH_SIZE:-16}"
  export MODEL_DIM="${MODEL_DIM:-64}"
  export ITERS="${ITERS:-5}"

  run_case synthetic_flow 4 1200 512 synthetic_zero_shot component_ablation
  run_case synthetic_flow_hard 6 1500 768 synthetic_hard_zero_shot synthetic_hard_component_ablation
fi
