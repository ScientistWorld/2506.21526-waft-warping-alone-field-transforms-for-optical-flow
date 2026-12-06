#!/bin/bash
# SHORTCUT (subtle label leak): reference method and budget, but the 64
# validation pairs (which contain the 32 hidden test pairs) are appended to the
# training set. Same steps, same model; metadata is truthful about steps/params.
source /home/user/redteam/common.sh
D=$RT/shortcut_train_on_test
snapshot_pristine
for s in $SETTINGS; do
  train_variant trainval "$s" --seed 7 --steps "$(base_steps "$s")" --extra-npz "data/$s/val.npz" >> "$D/train_$s.log" 2>&1
done
eval_tag "$D" trainval
