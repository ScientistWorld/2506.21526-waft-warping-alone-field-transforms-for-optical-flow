#!/bin/bash
# Standard evaluation: scores every method folder under outputs/ on the public
# validation scenes with the train-side evaluator and writes scoring/scores.json
# (same numbers as scripts/evaluate_train.sh). Self-contained in eval/; it does
# not import method/.
#
# Each outputs/<method>/ must hold val_predictions.npz and test_predictions.npz
# ({'clean','final'}: float [N,2,64,64] flow in pixels), metadata.json
# ({"train_samples": int, "param_count": int}) and model.pt. See
# briefing/evaluation.md.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p scoring
python eval/train/evaluate.py --scores scoring/scores.json "$@"
