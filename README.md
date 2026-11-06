# WAFT: Warping-Alone Field Transforms for Optical Flow

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2506.21526"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2506.21526-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2506.21526](https://arxiv.org/abs/2506.21526) |
|:---|:---|
| **Domain** | Computer Vision / Optical Flow |
| **TL;DR** | WAFT replaces optical-flow cost volumes with current-flow feature warping and iterative transformer updates, achieving strong accuracy with lower memory cost. |

## Summary

The paper studies dense optical-flow estimation between two video frames. It challenges the assumption that modern high-performing iterative methods need cost volumes by using feature-space warping as the only correspondence lookup. The model repeatedly warps frame-2 features using the current flow estimate and refines the result with a DPT-style update module. The paper reports state-of-the-art or competitive results on Spring, Sintel, and KITTI with favorable memory and latency trade-offs.

## Problem

Given two adjacent RGB frames, predict a dense 2D displacement vector for every pixel in the first frame. The prediction should match the ground-truth motion field in pixel units across smooth regions, sharp object boundaries, occlusion-like discontinuities, and moderate-to-large displacements.

## The paper's method

WAFT shows that strong iterative optical-flow estimation does not require a cost volume. It replaces cost-volume lookup with high-resolution feature-space warping driven by the current flow estimate.

## Key results of the paper

- WAFT-Twins-a2 reports 1.02 Sintel Clean EPE and 3.53 KITTI Fl-all on public benchmark settings.
- WAFT-Twins-a2 reports 2.98 KITTI train EPE and 9.9 Fl-all in zero-shot evaluation.
- The ablation table reports a large degradation when refinement is run without feature warping.
- This compact reproduction reaches `core_claim_plus`: the WAFT-style method beats zero-flow and a same-capacity no-warp ablation on two deterministic dense-flow settings.

## Run it

```bash
pip install sciworld
sw research 2506.21526 --mode innovate --agent claude-code
sw evaluate 2506.21526
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

