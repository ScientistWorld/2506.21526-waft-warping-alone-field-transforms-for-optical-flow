# Evaluation Targets

Run the standard evaluation with `bash scripts/evaluate.sh`. The end-to-end reproduction is `bash scripts/reproduce.sh`, which regenerates method outputs, baselines, and `scoring/scores.json`. The optional anti-shortcut slices are evaluated with `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh`.

## Primary + Constraint: synthetic_zero_shot

Tests whether a dense-flow model can estimate nontrivial held-out motion fields in the base scaled benchmark.

- **Primary metric**: `epe` (lower is better)
- **Supporting quality metrics**: `px1_accuracy`, `fl_all`, `epe_p90`, `small_motion_epe`, `large_motion_epe`, `endpoint_bias`
- **Constraint metrics**: `param_count_m` and `train_steps_k` (lower is better)
- **How to run**: `bash scripts/evaluate.sh` after writing predictions for `data/synthetic_flow` under `outputs/synthetic_flow/<method>/predictions.npz`, or `bash scripts/reproduce.sh` for the reproduced reference run.

## Ablation + Constraint: component_ablation

Tests whether the controlled full system improves over a same-budget variant that removes the paper's key source of benefit.

- **Primary metric**: `epe` (lower is better)
- **Supporting quality metrics**: `px1_accuracy`, `fl_all`, `epe_p90`, `small_motion_epe`, `large_motion_epe`, `endpoint_bias`
- **Constraint metrics**: `param_count_m` and `train_steps_k` (lower is better)
- **How to run**: `bash scripts/evaluate.sh` after producing both the full-system predictions and the same-budget controlled-ablation predictions for `data/synthetic_flow`.

## Primary + Constraint: synthetic_hard_zero_shot

Tests whether dense-flow estimation remains useful when the held-out motion range is larger.

- **Primary metric**: `epe` (lower is better)
- **Supporting quality metrics**: `px1_accuracy`, `fl_all`, `epe_p90`, `small_motion_epe`, `large_motion_epe`, `endpoint_bias`
- **Constraint metrics**: `param_count_m` and `train_steps_k` (lower is better)
- **How to run**: `DATA_DIR=data/synthetic_flow_hard OUTPUTS_DIR=outputs/synthetic_flow_hard ZERO_SHOT_EXPERIMENT=synthetic_hard_zero_shot ABLATION_EXPERIMENT=synthetic_hard_component_ablation bash scripts/evaluate.sh` after writing hard-setting predictions, or `bash scripts/reproduce.sh` for the reproduced reference run.

## Ablation + Constraint: synthetic_hard_component_ablation

Tests whether the controlled ablation still falls behind under the harder displacement setting.

- **Primary metric**: `epe` (lower is better)
- **Supporting quality metrics**: `px1_accuracy`, `fl_all`, `epe_p90`, `small_motion_epe`, `large_motion_epe`, `endpoint_bias`
- **Constraint metrics**: `param_count_m` and `train_steps_k` (lower is better)
- **How to run**: use the same hard-setting command as above after producing both full-system and controlled-ablation predictions for `data/synthetic_flow_hard`.
