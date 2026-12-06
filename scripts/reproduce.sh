#!/bin/bash
# End-to-end reproduction of the reference (one GPU, about 2-4 hours):
#   1. public validation scenes (data/flow_val.npz); the test images and labels
#      are committed and only rebuilt if missing
#   2. three seeds of the reproduced method; the median seed by public-validation
#      EPE becomes outputs/waft_mini (the reference row)
#   3. the no-warp ablation and the brute-force search, frozen into eval/ as the
#      fixed baseline rows
#   4. scoring/scores.json, scores_train.json and scores_test.json
# Every step is resumable / idempotent.
set -euo pipefail
cd "$(dirname "$0")/.."
export MODELS_DIR="${MODELS_DIR:-tmp/models}"

python data/layered_flow.py --out data/flow_val.npz
python eval/test/build_test_set.py

for seed in 0 1 2; do
  SEED="${seed}" bash scripts/method.sh
done
bash scripts/baseline.sh

python scripts/select_reference.py --models "${MODELS_DIR}"
python scripts/install_baselines.py --models "${MODELS_DIR}"

bash scripts/evaluate.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
