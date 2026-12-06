#!/bin/bash
# Train-side evaluation: scores every method folder under outputs/ on the public
# validation scenes (data/flow_val.npz) and writes scoring/scores_train.json.
# Reads saved predictions only; it never trains or runs a method.
#
#   bash scripts/evaluate_train.sh                # all methods under outputs/
#   bash scripts/evaluate_train.sh --outputs-dir some/other/outputs
set -euo pipefail
cd "$(dirname "$0")/.."
python eval/train/evaluate.py --scores scoring/scores_train.json "$@"
