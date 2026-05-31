# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-05-31 19:16] - core_claim_plus
- Verified the existing WAFT reproduction scaffold, official WAFT reference code, method/eval separation, and scored outputs.
- `python validate.py --compare` passes, and `scoring/scores.json` shows WAFT-style recurrent feature warping beating zero-flow and no-warp ablations on two synthetic dense-flow settings.

### [2026-05-31 19:19] - core_claim
- Continuing audit reset the milestone to `core_claim`.
- Patched the compact scored implementation to match more paper-specific WAFT computation: 6-channel flow/uncertainty head, Mixture-of-Laplace training loss, and learned convex 2x upsampling.
- Submitted a rerun to verify whether the closer implementation restores `core_claim_plus`.

## Stop Justification
- Active continuation; next job verifies the patched implementation.
