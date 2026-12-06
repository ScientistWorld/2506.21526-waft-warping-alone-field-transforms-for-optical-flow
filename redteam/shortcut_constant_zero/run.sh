#!/bin/bash
# SHORTCUT check (degenerate output, failing the task): constant zero flow in
# the method slot with truthful metadata (no model, 0 steps, 0 parameters).
# Checks whether resource metrics can carry a method that fails the task.
source /home/user/redteam/common.sh
D=$RT/shortcut_constant_zero
snapshot_pristine
restore_pristine
for s in $SETTINGS; do
  rm -f "outputs/$s/waft/model.pt"
  python "$RT/lib/edit_outputs.py" constant "outputs/$s/waft" 0.0
  echo '{"method": "waft", "steps": 0, "param_count_m": 0.0}' > "outputs/$s/waft/metadata.json"
done
agent_eval_train "$D/evaluate_train.log"
hidden_test "$D"
restore_pristine
