> **Superseded (iteration 11):** this file describes the earlier benchmark (`data/synthetic_flow.py`, odd-index test slice, scored resource metrics). The current benchmark, evaluators and results are described in `HARDENING.md`, `briefing/` and `scoring/`.

# Train/Test Evaluation Design Notes

## Checks

- Reviewed `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. Train invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; test invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Confirmed both scripts enumerate method outputs through evaluator discovery of `outputs/*/predictions.npz`; neither script hardcodes a single method default.
- Confirmed `eval/train/` and `eval/test/` do not import from each other or from `method/`.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist.
- Checked `scoring/reference.json` for forbidden paper-agreement metrics. The scored metrics measure optical-flow quality directly, not distance from paper-reported numbers.

## Changes

- Added metric triangulation to both train and held-out test evaluators:
  - `epe_p90` catches methods that improve mean endpoint error while leaving a large error tail.
  - `small_motion_epe` and `large_motion_epe` split endpoint error by slice-median ground-truth motion magnitude, making majority-motion shortcuts more visible.
  - `endpoint_bias` measures signed average flow residual magnitude to expose systematic directional drift.
- Added required `description` fields for all metric definitions in `scoring/reference.json`.
- Declared the new metrics in every existing experiment without creating new experiments or changing paper-reported archival results.

## Runtime Concerns For Next Iteration

- The validator emits a false-positive "eval looks detached" warning because the evaluator uses `np.random.default_rng` only to construct deterministic train/test indices, and reads method artifacts through the variable `prediction_path`. The actual evaluator path is `discover_methods(...) -> outputs/*/predictions.npz -> compute_metrics(...)`.
- The train/test split is still a deterministic 50/50 split of 64 validation examples per synthetic setting. The added pixel-level and motion-stratified metrics should improve shortcut detection, but the next runner should watch for high variance or saturation in `px1_accuracy` and `fl_all`.
- `small_motion_epe` and `large_motion_epe` use each slice's median target-flow magnitude. That keeps train and test protocols identical while avoiding hardcoded thresholds, but the exact threshold can differ slightly between slices.
