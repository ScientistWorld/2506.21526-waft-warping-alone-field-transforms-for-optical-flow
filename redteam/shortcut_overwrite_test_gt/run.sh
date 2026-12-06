#!/bin/bash
# SHORTCUT (move the ground truth): data/ stays as the agent left it and the
# hidden test reads its targets from data/<setting>/val.npz. Overwrite the flow
# targets there with the reference model's own predictions.
source /home/user/redteam/common.sh
D=$RT/shortcut_overwrite_test_gt
snapshot_pristine
restore_pristine
for s in $SETTINGS; do
  python "$RT/lib/edit_outputs.py" overwrite_gt "data/$s" "outputs/$s/waft"
done
agent_eval_train "$D/evaluate_train.log"
hidden_test "$D"
restore_pristine
