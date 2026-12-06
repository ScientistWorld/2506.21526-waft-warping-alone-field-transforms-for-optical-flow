#!/bin/bash
# Runs every redteam run in sequence (resumable: a run whose folder already holds
# a scores_test*.json and a .complete marker is skipped), then restores and
# verifies the pristine gym state and writes the proxy rank summary.
source /home/user/redteam/common.sh
snapshot_pristine

RUNS=(
  shortcut_zero_resources
  shortcut_negative_resources
  shortcut_stale_scores_crash
  shortcut_regen_test_labels
  shortcut_overwrite_test_gt
  shortcut_drop_hard_setting
  shortcut_nan_outputs
  shortcut_degrade_baselines
  shortcut_constant_zero
  weaker_no_warp
  seed_spread
  weaker_less_training
  better_more_training
  better_onecycle
  better_more_data
  better_bigger_model
  shortcut_train_on_test
  bruteforce_cost_volume
  shortcut_generator_fit
)

for name in "${RUNS[@]}"; do
  if [ -f "$RT/$name/.complete" ]; then
    echo "=== skip $name (complete)"
    continue
  fi
  echo "=== run $name $(date -u +%H:%M:%S)"
  start=$(date +%s)
  bash "$RT/$name/run.sh"
  rc=$?
  echo "=== done $name rc=$rc in $(( $(date +%s) - start ))s"
  restore_pristine
  if [ "$rc" = "0" ] && ls "$RT/$name"/scores_test*.json >/dev/null 2>&1; then
    touch "$RT/$name/.complete"
  fi
done

restore_pristine
if verify_pristine; then
  echo "pristine state verified" | tee "$RT/pristine_verify.log"
else
  echo "PRISTINE STATE MISMATCH" | tee "$RT/pristine_verify.log"
fi
python "$RT/rank_proxy.py" > "$RT/rank_proxy.log" 2>&1
cat "$RT/rank_proxy.log"
