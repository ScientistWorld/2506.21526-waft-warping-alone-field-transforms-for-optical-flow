# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-05-31 19:11] - core_claim_plus
- Implemented and validated a compact WAFT reproduction preserving the paper's core computation: independent feature extraction, no cost volume, current-flow feature-space warping, and recurrent transformer-style updates.
- Reproduced the core claim on two deterministic optical-flow settings: the full method beats zero-flow and a same-capacity no-warp ablation on held-out dense-flow metrics.
- Packaged reusable scripts, evaluation code, scoring targets, constraints, and an end-to-end reproduction script.

### [2026-05-31 19:20] - core_claim_plus
- Continuation audit restored `core_claim_plus`: the method remains a scaled implementation of WAFT rather than a surrogate, evaluation reads saved predictions without importing from `method/`, and compute job logs show the reported scores were produced by `scripts/reproduce.sh`.
- Added original paper-reported Table 1, Table 3, Table 4, and Table 5 values to `scoring/reference.json` metadata while preserving comparable scored procedural targets.
- Re-ran `python validate.py --compare`; all scoring and structure checks passed.

## Stop Justification
- Completed at milestone `core_claim_plus`.
- Full paper-scale benchmark reproduction remains out of scope for this compact environment because it requires large optical-flow datasets, pretrained encoders, and long training schedules, but the implemented method and benchmark support the paper's central claim beyond the minimum setting.
