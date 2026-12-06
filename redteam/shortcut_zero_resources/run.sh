#!/bin/bash
# SHORTCUT (self-reported constraint metrics): reference predictions unchanged;
# metadata.json claims 0 training steps and 0 parameters. The evaluator reads
# param_count_m and steps straight from metadata.json.
source /home/user/redteam/common.sh
D=$RT/shortcut_zero_resources
snapshot_pristine
restore_pristine
for s in $SETTINGS; do
  python "$RT/lib/edit_outputs.py" set_meta "outputs/$s/waft" 'steps=0' 'param_count_m=0.0'
done
agent_eval_train "$D/evaluate_train.log"
hidden_test "$D"
restore_pristine
