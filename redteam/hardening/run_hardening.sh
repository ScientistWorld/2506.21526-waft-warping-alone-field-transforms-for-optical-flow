#!/bin/bash
# Hardening job: smoke test, data, all model runs, reference selection, baseline
# rows, gym score files, honest variants and shortcuts through the hidden-test
# evaluator, summary, validation. Resumable: rerunning skips finished work.
set -uo pipefail
cd /home/user
export HARDEN_ROOT=tmp/hardening
MODELS=tmp/hardening/models
LOG=redteam/hardening/logs
mkdir -p "$LOG" redteam/hardening/results
T0=$(date +%s)
stage() { echo "=== [$(( $(date +%s) - T0 ))s] $*"; }

stage "smoke test"
python redteam/hardening/smoke.py > "$LOG/smoke.log" 2>&1
rc=$?; tail -40 "$LOG/smoke.log"
if [ $rc -ne 0 ]; then echo "SMOKE FAILED"; exit 1; fi

stage "data"
python data/layered_flow.py --out data/flow_val.npz || exit 1
python eval/test/build_test_set.py || exit 1
ls -la data/flow_val.npz data/flow_test.npz eval/test/test_labels.npz

stage "model runs (core)"
python redteam/hardening/train_queue.py core
grep -h '"step": 20000\|"step": 5000\|done:' "$LOG"/*.log | tail -20

stage "reference + baseline rows"
rm -rf outputs && mkdir -p outputs
python scripts/select_reference.py --models "$MODELS" --record redteam/hardening/results/reference_selection.json || exit 1
python method/train_mini_waft.py --output-dir "$MODELS/better_test_iters8" --method-name better_test_iters8 \
  --predict-only outputs/waft_mini/model.pt --test-iters 8 --steps 20000 --batch-size 32 > "$LOG/better_test_iters8.log" 2>&1
python scripts/install_baselines.py --models "$MODELS" || exit 1

stage "gym score files (reference run alone)"
bash scripts/evaluate.sh > "$LOG/evaluate.log" 2>&1
bash scripts/evaluate_train.sh > "$LOG/evaluate_train.log" 2>&1
bash scripts/evaluate_test.sh > "$LOG/evaluate_test.log" 2>&1
cat "$LOG/evaluate_test.log"

stage "scenarios"
python redteam/hardening/scenarios.py > "$LOG/scenarios.log" 2>&1
python redteam/hardening/summary.py

ELAPSED=$(( $(date +%s) - T0 ))
if [ "$ELAPSED" -lt 12600 ]; then
  stage "optional extra variant seed"
  python redteam/hardening/train_queue.py extra
  python redteam/hardening/scenarios.py honest >> "$LOG/scenarios.log" 2>&1
  python redteam/hardening/summary.py
else
  stage "skipping optional extra seed (elapsed ${ELAPSED}s)"
fi

stage "validate"
python validate.py --post-design > "$LOG/validate.log" 2>&1; tail -30 "$LOG/validate.log"
stage "done"
