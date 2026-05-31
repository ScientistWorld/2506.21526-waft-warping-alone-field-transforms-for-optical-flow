# Experiment Overview

## synthetic_zero_shot

Tests whether a dense optical-flow system solves the central held-out correspondence task on procedurally generated image pairs. The experiment measures overall flow quality against a trivial reference under fixed data, preprocessing, model-size accounting, and training-budget accounting.

## component_ablation

Tests whether the main claimed source of improvement contributes beyond the surrounding training and evaluation setup. The experiment compares the full reproduced system with a controlled same-budget variant so that the score reflects the value of the varied component rather than resource differences.

## synthetic_hard_zero_shot

Repeats the held-out dense-flow benchmark with larger procedural displacements. This checks whether the result extends beyond the easiest scaled setting while keeping the same resource accounting visible.

## synthetic_hard_component_ablation

Repeats the controlled same-budget comparison on the larger-displacement setting. This checks whether the same conclusion remains detectable when motion range is harder.
