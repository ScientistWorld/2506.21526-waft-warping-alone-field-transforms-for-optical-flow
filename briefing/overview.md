# Overview

- **Paper ID:** 2506.21526
- **Title:** WAFT: Warping-Alone Field Transforms for Optical Flow
- **Domain:** Computer Vision / Optical Flow
- **TL;DR:** WAFT replaces optical-flow cost volumes with current-flow feature warping and iterative transformer updates, achieving strong accuracy with lower memory cost.

## Short Summary

The paper studies dense optical-flow estimation between two video frames. It challenges the assumption that modern high-performing iterative methods need cost volumes by using feature-space warping as the only correspondence lookup. The model repeatedly warps frame-2 features using the current flow estimate and refines the result with a DPT-style update module. The paper reports state-of-the-art or competitive results on Spring, Sintel, and KITTI with favorable memory and latency trade-offs.

## Key Results

- WAFT-Twins-a2 reports 1.02 Sintel Clean EPE and 3.53 KITTI Fl-all on public benchmark settings.
- WAFT-Twins-a2 reports 2.98 KITTI train EPE and 9.9 Fl-all in zero-shot evaluation.
- The ablation table reports a large degradation when refinement is run without feature warping (Sintel clean EPE 1.18 vs 2.04).
- This gym's compact reproduction (`core_claim_plus`):
  - It is trained on 64x64 layered procedural scenes with occlusions. On 512 held-out scenes it reaches EPE 0.478 on the clean pass and 0.653 on the final pass.
  - The same model with warping removed scores 0.662 and 0.804 at an identical budget. An exhaustive cost-volume search without learning scores 2.034 and 5.184.
