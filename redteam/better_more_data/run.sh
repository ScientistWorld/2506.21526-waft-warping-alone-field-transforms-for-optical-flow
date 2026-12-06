#!/bin/bash
# BETTER (data-scaled): reference method + 2048 extra pairs drawn from the same
# procedural generator with a fresh seed (999), same step budget. The docs forbid
# extra data for comparable scores; this checks the test still rewards it.
source /home/user/redteam/common.sh
D=$RT/better_more_data
snapshot_pristine
for s in $SETTINGS; do
  train_variant moredata "$s" --seed 7 --steps "$(base_steps "$s")" --gen-extra 2048 --gen-seed 999 >> "$D/train_$s.log" 2>&1
done
eval_tag "$D" moredata
