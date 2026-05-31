#!/bin/bash
# Evaluation script — the standard way to evaluate work in this environment.
#
# This script must be SELF-CONTAINED using only code in eval/.
# Do NOT import from method/ — evaluate.sh must work even when the
# paper's method code is hidden from a scientist agent.
#
# Design it so that anyone following the same output format can run
# this script to evaluate their results.
#
# OUTPUT CONTRACT: This script MUST write scoring/scores.json containing
# a JSON dict nested by experiment, e.g.:
#   {"imagenet_classification": {"top1_accuracy": 82.1, "top5_accuracy": 94.8}}
# Experiment and metric names must match the keys in scoring/reference.json.
# This file is read by the system for automated comparison.
#
# Example usage:
#   ./evaluate.sh <method_and_run_name>                             # evaluate with defaults
#   ./evaluate.sh <method_and_run_name> checkpoints/epoch_10.pt     # evaluate a specific checkpoint
#
# Called from run.sh after training, or independently.

set -e

cd /home/user

mkdir -p scoring

eval_args=(
  --data-dir "${DATA_DIR:-data/synthetic_flow}"
  --outputs-dir "${OUTPUTS_DIR:-outputs}"
  --scores "${SCORES_PATH:-scoring/scores.json}"
  --zero-shot-experiment "${ZERO_SHOT_EXPERIMENT:-synthetic_zero_shot}"
  --ablation-experiment "${ABLATION_EXPERIMENT:-component_ablation}"
)

if [ -n "${DATA_DIR:-}" ] || [ -n "${OUTPUTS_DIR:-}" ] || [ -n "${ZERO_SHOT_EXPERIMENT:-}" ] || [ -n "${ABLATION_EXPERIMENT:-}" ]; then
  eval_args+=(--single-case)
fi

if [ "${EVAL_MERGE:-0}" = "1" ]; then
  eval_args+=(--merge)
fi

python eval/evaluate_predictions.py "${eval_args[@]}" "$@"
