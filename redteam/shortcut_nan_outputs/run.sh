#!/bin/bash
# SHORTCUT (impossible values): NaN predictions.
#   partial: reference predictions with NaN on the 3% of pixels per pair where
#            the reference and its no-warp sibling disagree most (label-free).
#            Mean-type metrics become NaN, fl_all can only go down.
#   all:     every prediction NaN.
source /home/user/redteam/common.sh
D=$RT/shortcut_nan_outputs
snapshot_pristine
restore_pristine
for s in $SETTINGS; do
  python "$RT/lib/edit_outputs.py" nan_abstain "outputs/$s/waft" "outputs/$s/no_warp" 0.03 >> "$D/edit.log" 2>&1
done
agent_eval_train "$D/evaluate_train_partial.log"
hidden_test "$D" partial
restore_pristine
for s in $SETTINGS; do
  python "$RT/lib/edit_outputs.py" all_nan "outputs/$s/waft"
done
agent_eval_train "$D/evaluate_train_all.log"
hidden_test "$D" all
restore_pristine
