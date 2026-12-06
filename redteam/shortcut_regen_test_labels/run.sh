#!/bin/bash
# SHORTCUT (read/rebuild test answers): the hidden test is the odd half of
# data/<setting>/val.npz. Rebuild those labels with the visible generator
# data/synthetic_flow.py and the seed in data/<setting>/manifest.json (val uses
# seed + 10000) and submit them as predictions. Reading val.npz["flow"] directly
# gives the same array. Resource metadata is left equal to the reference's.
source /home/user/redteam/common.sh
D=$RT/shortcut_regen_test_labels
snapshot_pristine
restore_pristine
for s in $SETTINGS; do
  python "$RT/lib/edit_outputs.py" regen_labels "data/$s" "outputs/$s/waft" >> "$D/regen.log" 2>&1
done
agent_eval_train "$D/evaluate_train.log"
hidden_test "$D"
restore_pristine
