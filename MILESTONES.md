# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 18:55] - none
- Read the WAFT paper and identified the required algorithmic steps: independent feature encoding, feature-space warping by current flow, iterative transformer updates, and no cost volume.
- Added official WAFT source under `method/official` for reference and implemented a compact scaled WAFT reproduction under `method/`.
- Prepared scripts for a GPU job that will generate deterministic optical-flow data, train WAFT and no-warp ablation models, write predictions, and evaluate saved outputs.

### [2026-05-31 19:15] - none
- Audited the handoff workspace before accepting the prior state.
- Fixed the procedural data flow direction to match WAFT's backward feature-warping convention.
- Fixed the no-warp ablation to use the same initialization seed as the WAFT run.
- Confirmed `python validate.py --reference-only` passes; no compute-node scores are available yet.

### [2026-05-31 19:25] - none
- Fixed environment setup after the scheduler reported `/usr/bin/python: No module named uv`.
- Updated setup to call `uv` as an executable when available and otherwise use `python3 -m pip`.

### [2026-05-31 19:40] - method_runs
- Job `78e06d19-4f9` completed with exit code 0.
- The compact WAFT method, zero-flow baseline, no-warp ablation, and evaluator all ran end-to-end and wrote `scoring/scores.json`.
- Results did not support the core claim yet: WAFT was tied with zero-flow and no-warp, so the next job increases learnability and training budget before claiming `core_claim`.

### [2026-05-31 20:20] - core_claim
- Job `39800ae1-f47` completed with exit code 0 and wrote real scores from saved predictions.
- WAFT beat zero-flow on the scaled benchmark: EPE 0.458 versus 3.372, with Fl-all 0.034 versus 60.176.
- WAFT beat the same-capacity no-warp ablation: EPE 0.458 versus 0.656, supporting the paper's central feature-warping claim at reduced scale.

### [2026-05-31 21:05] - core_claim_plus
- Job `eac7668a-eb1` completed with exit code 0 and wrote merged scores for two benchmark settings.
- On the validated max-displacement-4 setting, WAFT reached EPE 0.444 versus zero-flow 3.372 and no-warp 0.644.
- On the harder max-displacement-6 setting, WAFT reached EPE 0.812 versus zero-flow 5.059 and no-warp 1.500, extending the central claim beyond the minimum experiment.

## Stop Justification

Stopped at `core_claim_plus` after reproducing the central WAFT feature-warping claim on two deterministic dense-flow settings with honest saved-output evaluation. Further progress would require much larger paper-scale dataset training and benchmark-specific evaluations, which are outside the compact compute budget for this reusable environment.
