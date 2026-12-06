#!/bin/bash
# WEAKER: reference method with 1/4 of the training steps (300 / 375).
source /home/user/redteam/common.sh
D=$RT/weaker_less_training
snapshot_pristine
for s in $SETTINGS; do
  train_ref steps025x "$s" --seed 7 --steps $(( $(base_steps "$s") / 4 )) >> "$D/train_$s.log" 2>&1
done
eval_tag "$D" steps025x
