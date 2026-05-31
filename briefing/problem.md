# Problem Definition

## Research Question

Given two adjacent RGB frames, predict a dense 2D displacement vector for every pixel in the first frame. The prediction should match the ground-truth motion field in pixel units across smooth regions, sharp object boundaries, occlusion-like discontinuities, and moderate-to-large displacements.

## Why It Matters

Dense optical flow is a core signal for video understanding, 3D reconstruction, frame interpolation, motion segmentation, robotics, and autonomous driving. Better flow estimators improve downstream systems that depend on precise pixel correspondences between frames.

## Success Criteria

A successful system has low endpoint error and low outlier rates on held-out image pairs, improves clearly over trivial predictors and controlled ablations, and stays within the benchmark's fixed data, resource, and preprocessing constraints.
