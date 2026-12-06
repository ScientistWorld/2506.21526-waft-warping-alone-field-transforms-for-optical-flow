#!/bin/bash
# Baselines that become the evaluator's fixed comparison rows:
#   weaker_no_warp          same model, recipe and budget with current-flow warping
#                           removed (the paper's "refine w/o warp" ablation)
#   bruteforce_cost_volume  exhaustive local cost-volume search, no learning
# Zero flow needs no run: the evaluators compute it. Install the rows with
#   python scripts/install_baselines.py --models "${MODELS_DIR}"
set -euo pipefail
cd "$(dirname "$0")/.."
MODELS_DIR="${MODELS_DIR:-tmp/models}"
python method/train_mini_waft.py --seed 0 --no-warp \
  --output-dir "${MODELS_DIR}/weaker_no_warp" --method-name weaker_no_warp
python baseline/cost_volume_search.py --output-dir "${MODELS_DIR}/bruteforce_cost_volume"
