#!/bin/bash
# Hidden-test evaluation: scores every method folder under outputs/ on the
# held-out test scenes and writes scoring/scores_test.json. Ground truth,
# baseline rows, thresholds and the resource budget are fixed inside eval/test/.
# Runs with no arguments; reads saved predictions only.
set -euo pipefail
cd "$(dirname "$0")/.."
python eval/test/evaluate.py --scores scoring/scores_test.json "$@"
