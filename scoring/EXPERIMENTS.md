# Experiment Overview

<!-- Do not edit this unless you decide to stop -->

<!--
Describe, at a high level, what each experiment in `scores.json` is trying to
establish.

This file is for future scientist agents. They should be able to read it and
understand what each experiment is about WITHOUT learning the paper's method.

Rules:
- This must correspond EXACTLY to the experiments in `scores.json`
- The section heading for each experiment must be the exact experiment name from the keys in `scores.json`
- Describe the experiment's scientific purpose, not the implementation
- Do NOT describe the method, architecture, algorithm, loss, or training recipe
- Do NOT include numerical results from the paper or your reproduction
- If an experiment is not in `scores.json`, do not list it here

Good examples (these should be fuller and more specific than a one-line label,
but still stay method-agnostic):

## main_benchmark
Tests whether the reproduced system succeeds on the paper's central evaluation
task under the main benchmark setting used to support the headline claim. This
should make clear that the experiment exists to measure overall task success in
the paper's standard evaluation setup, not to describe the internal mechanism
used to obtain that result.

## robustness_shift
Tests whether the main claimed effect still holds when the evaluation setting is
made harder or shifted away from the paper's primary benchmark condition. This
should explain what kind of robustness question is being asked at a high level:
whether the paper's conclusion remains valid outside the narrow default
evaluation case.

## wrong_key_security
Tests whether the protected or hidden signal remains inaccessible under the
incorrect-access condition used in the paper's evaluation. This should explain
that the purpose is to validate the paper's security or privacy claim at a high
level, without describing the concrete mechanism used to protect the signal.

## component_ablation
Tests whether the paper's reported improvement is actually attributable to the
claimed source of benefit, rather than to unrelated aspects of the overall
system or evaluation setup. This should explain that the experiment exists to
separate the claimed causal contribution from generic confounders, without
describing the implementation details of the component being varied.

Bad examples:
- "Runs the 8-layer transformer with contrastive loss and cosine scheduler"
- "Uses the paper's memory module to improve retrieval"

Delete this comment block and fill in your actual experiments below.
-->

<!-- This is high-level only. Explain WHAT the experiment is trying to show, NOT HOW the method works. -->

## synthetic_zero_shot
Tests whether the reproduced system solves the central dense correspondence task on held-out procedurally generated image pairs. The experiment measures overall optical-flow quality against a trivial reference method under fixed data, preprocessing, model-size, and training-budget accounting.

## warping_ablation
Tests whether the main claimed source of improvement matters under the same training budget and model capacity. The experiment compares the full reproduced system to an ablated system that keeps the surrounding training, evaluation setup, and resource accounting fixed.

## synthetic_hard_zero_shot
Repeats the held-out dense-flow benchmark with larger procedural displacements. This tests whether the result is more than a narrow fit to the easiest scaled setting while keeping resource accounting visible.

## synthetic_hard_warping_ablation
Repeats the same-capacity ablation comparison on the larger-displacement setting. This tests whether the same conclusion still holds when the motion range is harder and the model/training budget remains comparable.
