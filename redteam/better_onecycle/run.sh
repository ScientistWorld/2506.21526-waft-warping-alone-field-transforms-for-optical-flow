#!/bin/bash
# BETTER (within budget, a real fix): the official WAFT schedule (OneCycleLR,
# pct_start 0.05, linear anneal) with a higher peak lr (8e-4) instead of the
# compact reproduction's constant 2e-4. Same steps, same model, same data.
source /home/user/redteam/common.sh
D=$RT/better_onecycle
snapshot_pristine
for s in $SETTINGS; do
  train_variant onecycle "$s" --seed 7 --steps "$(base_steps "$s")" --onecycle --lr 8e-4 >> "$D/train_$s.log" 2>&1
done
eval_tag "$D" onecycle
