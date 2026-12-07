> **Superseded (iteration 11):** this file describes the earlier benchmark (`data/synthetic_flow.py`, odd-index test slice, scored resource metrics). The current benchmark, evaluators and results are described in `HARDENING.md`, `briefing/` and `scoring/`.

# Verification Report

## Initial Assessment

The workspace started from a claimed `core_claim_plus` state. The claim was broadly justified: the compact method implementation, baselines, procedural data, evaluation code, and reproduced score artifacts were present, and `python validate.py --compare` passed. The remaining issues were packaging and scoring-contract issues rather than evidence of a broken reproduction.

## Issues Found

- **Minor:** `scoring/scores.json`, `scoring/scores_train.json`, and `scoring/scores_test.json` had not all been refreshed with the newly added resource constraint metrics.
- **Minor:** `eval/train/evaluate.py` and `eval/test/evaluate.py` did not report resource metrics before this verification pass.
- **Minor:** `scripts/evaluate.sh` worked when called by the reproduction script, but a plain standalone invocation after a two-setting run could default to the wrong output directory.
- **Minor:** several method-agnostic documentation files still contained template scaffolding or method-specific wording.
- **Minor:** the active ablation experiment and method keys initially exposed method-specific wording to from-scratch agents.
- **Cosmetic:** root-level `README.md` and `manifest.json` are device nodes in this environment, previously marked skip-worktree; they are not usable project documentation and are not part of the gym interface.

## Fixes Applied

- Added resource metric extraction to train/test evaluators using saved metadata or checkpoint parameter counts.
- Refreshed `scores.json`, `scores_train.json`, and `scores_test.json` from existing saved prediction artifacts so active scores include optical-flow quality and resource constraints.
- Updated the main evaluator to auto-discover the two standard scored settings when run standalone, while preserving explicit single-case evaluation through environment variables.
- Rewrote `briefing/problem.md`, `briefing/evaluation.md`, `scoring/EXPERIMENTS.md`, `scoring/TARGETS.md`, `scoring/CONSTRAINTS.md`, and `scoring/DIRECTION.md` to remove template text and keep from-scratch-visible guidance method-agnostic.
- Generalized active `reference.json` descriptions so scored metadata emphasizes scientific quantities and resource constraints, not reproduction fidelity.
- Renamed active ablation scoring/docs to method-neutral component-ablation keys while preserving reproduced metrics and backward-compatible artifact evaluation.
- Verified CPU refresh job `ab799b5d-768`, then reran `python validate.py` and `python validate.py --compare`; both pass with no evaluator-detachment warnings.

## Final Judgment

The workspace is ready to serve as a compact research gym. Improve-mode agents can build on the reproduced method and baselines, and from-scratch agents can use the problem definition, data, and evaluator without needing the method implementation. The scored benchmark captures both benefit metrics and resource constraints, train/test scoring artifacts are present, and `python validate.py` plus `python validate.py --compare` pass.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: compact deterministic procedural optical-flow data, not full paper-scale Sintel/KITTI/Spring training and leaderboard evaluation.
