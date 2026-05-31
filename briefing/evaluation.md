# Evaluation

How success is measured. Describe only the metrics, targets, and evaluation procedure — do NOT describe the paper's method or how they achieved these results. Think of this as a general evaluation protocal for other scientists trying to solve the same problem, where they should not see this paper's solution.

## Metrics

- **Endpoint error (EPE)**: mean Euclidean distance between predicted and ground-truth flow vectors in pixels; lower is better.
- **1px accuracy**: fraction of pixels with endpoint error below 1 pixel; higher is better.
- **Fl-all**: KITTI-style outlier percentage, where a pixel is an outlier if EPE is greater than 3 pixels and greater than 5% of the ground-truth flow magnitude; lower is better.

## Baselines and Targets

The reusable scaled benchmark compares against a zero-flow predictor and a same-capacity ablation. A good result must reduce EPE and Fl-all relative to both baselines while keeping the same training data, image resolution, iteration count, and model width.

Paper-scale reference targets include the WAFT results reported on Sintel, KITTI, and Spring. The most relevant claims are that WAFT reaches competitive or state-of-the-art EPE/outlier rates while using lower memory than cost-volume methods and that removing current-flow warping hurts accuracy.

## Evaluation Protocol

Run the method to write dense flow predictions for `data/synthetic_flow/val.npz` into `outputs/<method>/predictions.npz`. Then run `scripts/evaluate.sh`, which reads only saved predictions and the validation ground truth and writes `scoring/scores.json`. Training and evaluation use RGB tensors in `[0, 255]`, the same image size, and deterministic seeds.
