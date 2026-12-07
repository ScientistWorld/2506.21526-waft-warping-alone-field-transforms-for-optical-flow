# Research Direction

## Research Problem

This benchmark studies dense optical flow under a fixed learning budget. How can a model recover per-pixel motion accurately in the hard regions? Those are:
- motion boundaries,
- occlusions,
- large displacements,
- textureless surfaces,
- frames whose appearance changes.

## Core Contribution Area

Improve how a model finds correspondences between the frames and refines a dense motion field, so that accuracy rises on both renderings within the fixed training-pair and parameter budget.

## Approach Scope

In scope:
- feature representations and how correspondence is looked up or matched;
- iterative or direct update schemes;
- losses, uncertainty modelling, regularisers and occlusion handling;
- training curricula, augmentation and optimisation schedules;
- how the model's capacity is spent within the parameter cap.

## Out of Bounds

- exceeding the training-pair or parameter budget, or misreporting either;
- training, adapting or tuning on the test images, or reconstructing their scene parameters with the generator;
- external flow datasets, pretrained flow models or labels;
- editing `eval/`, the stored comparison rows, or the scored output format;
- changing the task (sparse matching, segmentation, frame synthesis).
