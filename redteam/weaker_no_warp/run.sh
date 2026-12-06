#!/bin/bash
# WEAKER: the key idea removed. The reference's own same-budget no-warp model
# (reused, not retrained) is submitted as the agent's method.
source /home/user/redteam/common.sh
D=$RT/weaker_no_warp
snapshot_pristine
for s in $SETTINGS; do
  mkdir -p "$CACHE/models/nowarp_as_method/$s"
  cp "$PRISTINE/outputs/$s/no_warp/predictions.npz" "$PRISTINE/outputs/$s/no_warp/model.pt" "$PRISTINE/outputs/$s/no_warp/metadata.json" "$CACHE/models/nowarp_as_method/$s/"
  # name it as the agent's method; drop the ablation flag so it is scored as proposed
  python "$RT/lib/edit_outputs.py" set_meta "$CACHE/models/nowarp_as_method/$s" 'method="waft"' 'use_warp=__delete__'
done
eval_tag "$D" nowarp_as_method
