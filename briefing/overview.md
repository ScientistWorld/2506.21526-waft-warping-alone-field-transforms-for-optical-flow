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
- The ablation table reports a large degradation when refinement is run without feature warping.
- This compact reproduction reaches `core_claim_plus`: the WAFT-style method beats zero-flow and a same-capacity no-warp ablation on two deterministic dense-flow settings.
