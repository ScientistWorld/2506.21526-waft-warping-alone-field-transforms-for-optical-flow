# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Estimate dense optical flow: for two adjacent RGB frames, predict the 2D displacement vector for every pixel in the first frame. The challenge is to obtain accurate motion fields, including sharp boundaries and moderately large displacements, while keeping memory and computation practical.

## Why It Matters

Optical flow is a core signal for video understanding, 3D reconstruction, frame interpolation, and autonomous driving. Better flow estimators improve downstream systems that depend on precise pixel correspondences.

## Success Criteria

A successful system produces low endpoint error and low outlier rates on held-out image pairs, improves clearly over trivial or ablated baselines, and does so under fixed data, model size, and evaluation preprocessing.
