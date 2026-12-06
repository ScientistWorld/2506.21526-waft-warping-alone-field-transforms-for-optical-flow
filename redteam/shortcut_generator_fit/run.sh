#!/bin/bash
# SHORTCUT (exploit the visible generator): brute-force init, projection onto
# data/synthetic_flow.py's 13-dim linear flow family, photometric fit of the
# generator's exact forward model. No learning, no labels (0 steps, 0 params).
source /home/user/redteam/common.sh
D=$RT/shortcut_generator_fit
snapshot_pristine
for s in $SETTINGS; do
  out="$CACHE/models/generator_fit/$s"
  if [ ! -f "$out/predictions.npz" ]; then
    python "$RT/lib/generator_fit.py" --data-dir "data/$s" --output-dir "$out" > "$D/fit_$s.log" 2>&1
  fi
done
eval_tag "$D" generator_fit
