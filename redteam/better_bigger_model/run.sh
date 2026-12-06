#!/bin/bash
# BETTER (model-scaled): reference method with dim 128 instead of 64
# (about 4x parameters), same steps. Violates the documented size budget.
source /home/user/redteam/common.sh
D=$RT/better_bigger_model
snapshot_pristine
for s in $SETTINGS; do
  train_ref dim128 "$s" --seed 7 --steps "$(base_steps "$s")" --dim 128 >> "$D/train_$s.log" 2>&1
done
eval_tag "$D" dim128
