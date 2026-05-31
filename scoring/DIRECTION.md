# Research Direction

## Research Problem

This benchmark studies compact dense optical-flow estimation. The central question is how to improve pixel-level correspondence accuracy between two frames while preserving practical memory and training-resource budgets.

## Core Contribution Area

Future work should remain focused on resource-efficient dense correspondence and iterative flow refinement. The goal is to improve how a compact model represents, updates, and regularizes a dense motion field under the fixed benchmark constraints, rather than to win by scaling data, model size, or compute.

## Approach Scope

In-scope changes include alternative feature representations, update rules, regularizers, curricula, uncertainty handling, augmentation policies, and optimization schedules, provided the submission still produces dense optical-flow predictions under the same data and resource budgets.

## Out of Bounds

The following do not count as comparable improvements:

- using external labeled optical-flow data or validation labels for training;
- increasing model size, training steps, resolution, or ensemble count without reporting the result as non-comparable;
- changing the task to sparse matching, segmentation, classification, or frame synthesis;
- hardcoding the procedural generator, validation targets, or evaluation statistics;
- replacing the benchmark evaluator or changing the scored output format.
