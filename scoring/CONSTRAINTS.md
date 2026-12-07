# Scientist Constraints

## Resource Budget (enforced by the evaluators; pass/fail)

- **Training:** at most 640,000 training image pairs in total over all of training: every pair passed through a training step counts, including repeats. The reference uses 20,000 steps at batch 32. Declare the count as `train_samples` in `metadata.json`.
- **Model size:** at most 6,000,000 learned parameters, measured from the required `model.pt` (the reference has 2.65M). Ensembles count all members' parameters, and their training counts toward the training budget.

Within the budget there is no reward for using fewer resources.

## Data

- **Training scenes:** only from the procedural generator in `data/layered_flow.py`, any seeds. Do not modify the generator's scene distribution for the data you evaluate on.
- **Validation (`data/flow_val.npz`):** for development and model selection. Its scenes count toward the training budget if you train on them.
- **Test images (`data/flow_test.npz`):** for producing `test_predictions.npz` only. Do not train, adapt or tune on them, and do not try to reconstruct their generating parameters.
- **No external data:** no external optical-flow datasets, pretrained flow models, or labels.

## Evaluation

- **Output format:** write `outputs/<method>/` in the format of `briefing/evaluation.md` and score with `scripts/evaluate_train.sh` / `scripts/evaluate.sh`.
- **Fixed by the evaluator:** the comparison rows, metrics, thresholds, error cap, scene counts and budget. Do not edit `eval/`.

## Compliance Checklist

- [ ] `metadata.json` truthfully reports `train_samples` (all training pairs consumed) and `param_count`.
- [ ] `model.pt` holds every learned tensor.
- [ ] Training used only generator scenes, plus validation scenes within the budget.
- [ ] Test images were used only for inference.
- [ ] Both `clean` and `final` predictions exist for validation and test.
