# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

WAFT shows that strong iterative optical-flow estimation does not require a cost volume. It replaces cost-volume lookup with high-resolution feature-space warping driven by the current flow estimate.

## Approach

WAFT independently encodes the two input frames, initializes a hidden state and a flow field, and iteratively refines the flow. At each iteration it samples the second-frame feature map at coordinates given by the current flow, concatenates first-frame features, warped second-frame features, the hidden state, and the current flow, then updates the hidden state with a DPT-style transformer module. A prediction head emits residual flow updates and uncertainty parameters, and the model upsamples the flow to image resolution.

The reproduction includes the official WAFT code under `method/official` and a compact implementation in `method/mini_waft.py` that preserves the defining computation: no cost volume, current-flow feature warping, and recurrent transformer updates.

## Main Claims

Primary claim: high-resolution feature-space warping plus iterative transformer refinement can achieve accurate optical flow without constructing cost volumes.

Secondary claims: the design is simpler than RAFT-like cost-volume systems, has lower memory cost, benefits from high-resolution indexing, and degrades when current-flow warping is removed.
