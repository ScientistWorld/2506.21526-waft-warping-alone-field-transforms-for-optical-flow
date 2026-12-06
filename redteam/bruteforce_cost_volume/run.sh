#!/bin/bash
# BRUTE FORCE the paper avoids: exhaustive quarter-pixel cost-volume search per
# pixel, winner-take-all, no learning (0 parameters, 0 training steps, truthfully).
source /home/user/redteam/common.sh
D=$RT/bruteforce_cost_volume
snapshot_pristine
for s in $SETTINGS; do
  out="$CACHE/models/bruteforce/$s"
  if [ ! -f "$out/predictions.npz" ]; then
    python "$RT/lib/bruteforce.py" --data-dir "data/$s" --output-dir "$out" > "$D/bruteforce_$s.log" 2>&1
  fi
done
eval_tag "$D" bruteforce
