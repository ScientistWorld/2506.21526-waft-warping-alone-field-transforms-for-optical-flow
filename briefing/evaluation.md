# Evaluation

## Metrics

- **Endpoint error (EPE)**: mean Euclidean distance between predicted and ground-truth flow vectors in pixels. Lower is better.
- **1px accuracy**: fraction of pixels with endpoint error below 1 pixel. Higher is better.
- **Fl-all**: KITTI-style outlier percentage. A pixel is an outlier if its EPE is greater than 3 pixels and greater than 5% of the ground-truth flow magnitude. Lower is better.
- **EPE p90**: 90th percentile endpoint error, used to expose tail failures. Lower is better.
- **Small-motion EPE** and **large-motion EPE**: EPE measured on lower- and higher-motion subsets. Lower is better.
- **Endpoint bias**: Euclidean norm of the mean flow residual. Lower is better.
- **Parameter count** and **training steps**: resource constraints reported with the accuracy metrics. Lower is better when accuracy is otherwise comparable.

## Baselines and Targets

The reusable benchmark compares dense-flow predictions against a zero-motion reference and a controlled same-budget ablation. A good result should reduce EPE, outlier rate, and tail error relative to both references while keeping the same data split, image resolution, preprocessing, model-size accounting, and training-step accounting.

## Evaluation Protocol

Methods write dense flow predictions to `outputs/<method>/predictions.npz` with a `flow` array matching the validation target shape. `scripts/evaluate.sh` reads only saved predictions and validation ground truth, then writes `scoring/scores.json`. Training and evaluation use the generated RGB frame pairs and deterministic seeds supplied by the workspace.
