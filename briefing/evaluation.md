# Evaluation

## What A Method Submits

One folder per method, `outputs/<method>/`. The folder name is the method's key in every score file. It must contain:

| file | content |
|---|---|
| `val_predictions.npz` | arrays `clean` and `final`, float `[256, 2, 64, 64]`: forward flow (x, y) in pixels for the scenes of `data/flow_val.npz` |
| `test_predictions.npz` | arrays `clean` and `final`, float `[512, 2, 64, 64]` for the images of `data/flow_test.npz` |
| `metadata.json` | `{"train_samples": <training image pairs consumed>, "param_count": <learned parameters>, ...}` |
| `model.pt` | `torch.save`d state dict of every learned tensor (an empty dict if nothing is learned) |

`baseline/zero_flow.py` writes a valid folder and can serve as a format example. The names `zero_flow`, `component_removed` and `cost_volume_search` are reserved for the fixed comparison rows, and folders with those names are ignored.

## Scoring

- `bash scripts/evaluate_train.sh` scores every folder on the public validation scenes and writes `scoring/scores_train.json`. `bash scripts/evaluate.sh` does the same and writes `scoring/scores.json`.
- The hidden test scores every folder's `test_predictions.npz` against held-out ground truth and writes `scoring/scores_test.json`. It uses the same metrics, budget and failure rules.

There are two experiments: `clean_pass` and `final_pass` (the two renderings of the same scenes). Each reports:

- **`epe`** (primary): mean endpoint error in pixels over all pixels. Per-pixel errors are capped at 32 px.
- **`outlier_1px`**: percentage of pixels with endpoint error > 1 px.
- **`fl_all`**: KITTI Fl-all, the percentage of pixels whose error exceeds both 3 px and 5% of the true motion magnitude.
- **`epe_unmatched`**: EPE on frame-1 pixels with no visible match in frame 2 (occluded or out of view).
- **`epe_large_motion`**: EPE on pixels whose true motion exceeds 8 px.

All metrics are lower-is-better and are recomputed from the raw predictions. Nothing a method writes is used as a score.

## Resource Budget (pass/fail)

- At most **640,000 training image pairs** (e.g. 20,000 steps at batch 32). This is declared in `metadata.json` as `train_samples`.
- At most **6,000,000 learned parameters**. The larger of the declared `param_count` and the tensor count measured in `model.pt` is checked.

## Failed Runs

A folder scores as failed, with the worst value of every metric in both experiments (EPE 32, percentages 100), if:
- it exceeds the budget;
- a required file is missing or unreadable;
- a prediction array is missing, mis-shaped, non-numeric or non-finite;
- its metadata is invalid (negative, NaN or non-numeric budget fields).

## Fixed Comparison Rows

Every score file also holds three rows fixed by the evaluator:
- `zero_flow`: zero motion.
- `component_removed`: a controlled, same-budget variant of the reference system with one component removed.
- `cost_volume_search`: exhaustive local matching over every candidate displacement in the search range, without learning.

The reference system's own row is `waft_mini`.
