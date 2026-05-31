#!/bin/bash
# Train-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh but writes scoring/scores_train.json and invokes
# eval/train/. This reads existing prediction artifacts; it does not train or
# regenerate method outputs.

set -e

cd /home/user

mkdir -p scoring

eval_args=(
  --data-dir "${DATA_DIR:-data/synthetic_flow}"
  --outputs-dir "${OUTPUTS_DIR:-outputs}"
  --scores "${SCORES_PATH:-scoring/scores_train.json}"
  --zero-shot-experiment "${ZERO_SHOT_EXPERIMENT:-synthetic_zero_shot}"
  --ablation-experiment "${ABLATION_EXPERIMENT:-component_ablation}"
)

if [ -n "${DATA_DIR:-}" ] || [ -n "${OUTPUTS_DIR:-}" ] || [ -n "${ZERO_SHOT_EXPERIMENT:-}" ] || [ -n "${ABLATION_EXPERIMENT:-}" ]; then
  eval_args+=(--single-case)
fi

if [ "${EVAL_MERGE:-0}" = "1" ]; then
  eval_args+=(--merge)
fi

python eval/train/evaluate.py "${eval_args[@]}" "$@"
