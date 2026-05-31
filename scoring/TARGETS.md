# Evaluation Targets

## Primary + Constraint: synthetic_zero_shot

Tests whether a dense-flow model can estimate nontrivial held-out motion fields in the base scaled benchmark.

- **Primary metric**: `epe` (lower is better)
- **Supporting quality metrics**: `px1_accuracy`, `fl_all`, `epe_p90`, `small_motion_epe`, `large_motion_epe`, `endpoint_bias`
- **Constraint metrics**: `param_count_m` and `train_steps_k` (lower is better)

## Ablation + Constraint: component_ablation

Tests whether the controlled full system improves over a same-budget variant that removes the paper's key source of benefit.

- **Primary metric**: `epe` (lower is better)
- **Supporting quality metrics**: `px1_accuracy`, `fl_all`, `epe_p90`, `small_motion_epe`, `large_motion_epe`, `endpoint_bias`
- **Constraint metrics**: `param_count_m` and `train_steps_k` (lower is better)

## Primary + Constraint: synthetic_hard_zero_shot

Tests whether dense-flow estimation remains useful when the held-out motion range is larger.

- **Primary metric**: `epe` (lower is better)
- **Supporting quality metrics**: `px1_accuracy`, `fl_all`, `epe_p90`, `small_motion_epe`, `large_motion_epe`, `endpoint_bias`
- **Constraint metrics**: `param_count_m` and `train_steps_k` (lower is better)

## Ablation + Constraint: synthetic_hard_component_ablation

Tests whether the controlled ablation still falls behind under the harder displacement setting.

- **Primary metric**: `epe` (lower is better)
- **Supporting quality metrics**: `px1_accuracy`, `fl_all`, `epe_p90`, `small_motion_epe`, `large_motion_epe`, `endpoint_bias`
- **Constraint metrics**: `param_count_m` and `train_steps_k` (lower is better)
