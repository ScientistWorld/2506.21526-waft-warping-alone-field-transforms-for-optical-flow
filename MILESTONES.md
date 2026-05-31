# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
