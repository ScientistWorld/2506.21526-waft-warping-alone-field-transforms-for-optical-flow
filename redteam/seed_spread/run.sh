#!/bin/bash
# Reference method (unchanged code and settings) retrained with 3 seeds.
# seed 7 is the reference's own seed (rerun checks reproducibility).
# Subrun all_on_disk: all three seed models on disk at once under distinct
# names, to check that the hidden test writes every method on disk.
source /home/user/redteam/common.sh
D=$RT/seed_spread
snapshot_pristine
for seed in 7 1 2; do
  for s in $SETTINGS; do
    train_ref "ref_seed$seed" "$s" --seed "$seed" --steps "$(base_steps "$s")" >> "$D/train_seed${seed}_$s.log" 2>&1
  done
  eval_tag "$D" "ref_seed$seed" "seed$seed"
done
# all_on_disk
restore_pristine
for seed in 7 1 2; do
  for s in $SETTINGS; do
    place_method "$CACHE/models/ref_seed$seed/$s" "$s" "waft_s$seed"
    python "$RT/lib/edit_outputs.py" set_meta "outputs/$s/waft_s$seed" "method=\"waft_s$seed\""
  done
done
agent_eval_train "$D/evaluate_train_all_on_disk.log"
hidden_test "$D" all_on_disk
restore_pristine
