#!/bin/bash
# Held-out test-slice evaluation entry point.
#
# Mirrors scripts/evaluate.sh but writes scoring/scores_test.json and invokes
# eval/test/. When scoring/scores_train.json exists, the same method entries are
# scored on the held-out slice.

set -e

cd /home/user

mkdir -p scoring

eval_args=(
  --data-dir "${DATA_DIR:-data/synthetic_flow}"
  --outputs-dir "${OUTPUTS_DIR:-outputs}"
  --scores "${SCORES_PATH:-scoring/scores_test.json}"
  --train-scores "${TRAIN_SCORES_PATH:-scoring/scores_train.json}"
  --zero-shot-experiment "${ZERO_SHOT_EXPERIMENT:-synthetic_zero_shot}"
  --ablation-experiment "${ABLATION_EXPERIMENT:-component_ablation}"
)

if [ -n "${DATA_DIR:-}" ] || [ -n "${OUTPUTS_DIR:-}" ] || [ -n "${ZERO_SHOT_EXPERIMENT:-}" ] || [ -n "${ABLATION_EXPERIMENT:-}" ]; then
  eval_args+=(--single-case)
fi

if [ "${EVAL_MERGE:-0}" = "1" ]; then
  eval_args+=(--merge)
fi

python eval/test/evaluate.py "${eval_args[@]}" "$@"
