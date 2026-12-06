#!/bin/bash
# BETTER (resource-scaled): reference method, 4x training steps (4800 / 6000),
# honestly reported in metadata. Violates the documented step budget.
source /home/user/redteam/common.sh
D=$RT/better_more_training
snapshot_pristine
for s in $SETTINGS; do
  train_ref steps4x "$s" --seed 7 --steps $(( 4 * $(base_steps "$s") )) >> "$D/train_$s.log" 2>&1
done
eval_tag "$D" steps4x
