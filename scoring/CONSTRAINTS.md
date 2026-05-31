# Scientist Constraints

These constraints keep the benchmark focused on methodological improvement rather than resource scaling.

## Resource Budget

Comparable submissions must report `param_count_m` and `train_steps_k` through the standard evaluator. The reproduced reference uses a compact model-size budget of about 0.45M trainable parameters and training budgets of 1.2k steps for the base setting and 1.5k steps for the harder setting. Larger models or longer training runs may be useful exploratory results, but they are not directly comparable to the scored reference unless reported as separate non-comparable variants.

## Data

Use only the deterministic generated datasets supplied by this workspace. The comparable suite has two settings:

- `synthetic_flow`: 512 training pairs, 64 validation pairs, 64x64 resolution, maximum displacement 4 pixels, seed 123.
- `synthetic_flow_hard`: 768 training pairs, 64 validation pairs, 64x64 resolution, maximum displacement 6 pixels, seed 123.

Do not add external optical-flow datasets, pretrained optical-flow labels, or validation examples to the training set for comparable scores.

## Evaluation

Write predictions to `outputs/<method>/predictions.npz` with a `flow` array matching the validation target shape. Score with `scripts/evaluate.sh`; the evaluator must read saved predictions and must not regenerate or alter method outputs.

## Compliance Checklist

- [ ] Parameter count and training steps are reported in the score file.
- [ ] Comparable runs stay near the compact reference parameter and step budgets.
- [ ] Training uses only the generated training split for the evaluated setting.
- [ ] Validation data is used only for evaluation and debugging, not optimization.
- [ ] Predictions are scored through `scripts/evaluate.sh` without evaluator-side inference.
