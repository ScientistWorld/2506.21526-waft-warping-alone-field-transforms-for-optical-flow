# Paper's Method

## Key Contribution

WAFT (Warping-Alone Field Transforms) shows that a strong iterative optical-flow method does not need a cost volume. Instead of comparing each pixel with many candidate pixels, every iteration does three things:
- warps the frame-2 feature map with the current flow estimate, fetching one feature vector per pixel at 1/2 resolution;
- concatenates it with the frame-1 features, the hidden state and the current flow;
- lets a DPT-style vision-transformer update module, whose attention handles long-range motion implicitly, predict the residual flow and Mixture-of-Laplace uncertainty.

The predictions are upsampled convexly 2x and trained with a gamma-weighted Mixture-of-Laplace sequence loss. There is no context encoder.

## Main Claims

- **Primary:** high-resolution feature warping plus iterative transformer refinement reaches state-of-the-art accuracy without a cost volume, with lower memory.
- **Ablations (paper Table 5):**
  - refining without warping is much worse;
  - a CNN (ConvGRU) update module is much worse;
  - 1/2-resolution indexing beats 1/8;
  - the context encoder is unnecessary.

## This Gym's Reproduction

`method/mini_waft.py` follows the official WAFT-a2 forward pass (`method/official/model/waft_a2.py`) with every module scaled down:

- **Input encoder:** the paper's "Res18" encoder variant (Table 5), i.e. the official ResNet18-Deconv U-Net, trained from scratch. It has widths 32/48/64/96 and gives 64-channel features at 1/2 resolution.
- **Update module:** a ViT (dimension 128, 4 blocks, 4 heads, patch 4 on the 1/2-resolution map, learned positional embedding) with a DPT reassemble/fusion head. Its input at each step is `concat(F(I1), Warp(F(I2), f), hidden, f)`. T = 5 iterations.
- **Head and loss:**
  - 6-channel flow and MoL head with convex 2x upsampling;
  - MoL loss with the official bounds `var_min=0`, `var_max=10`;
  - γ = 0.85.
- **Training (`method/train_mini_waft.py`):**
  - the official recipe: AdamW (weight decay 1e-5, eps 1e-8), OneCycle with 5% warm-up and linear annealing, peak LR 4e-4, batch 32, gradient clipping at 1.0;
  - 20,000 steps on the generator stream, half clean and half final;
  - 2.65M parameters.
- **Reference row:** `waft_mini` is the median of three seeds by public-validation EPE (`scripts/select_reference.py`).
- **Ablation (`--no-warp`):** the update module sees unwarped frame-2 features, i.e. the paper's "Refine w/o warp". It is stored as the `component_removed` row.

Departures from the paper are in scale only:
- 64x64 procedural scenes instead of Chairs/Things/Sintel/KITTI/Spring;
- no pretrained backbone;
- narrower modules;
- 20k instead of 50k+50k training steps.
