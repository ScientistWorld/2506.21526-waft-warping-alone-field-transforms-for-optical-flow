# Problem Definition

## Research Question

Given two consecutive RGB frames, predict the dense 2D motion (optical flow) of every pixel of the first frame: the displacement, in pixels, to where that surface point appears in the second frame.

## The Benchmark Scenes

All data are procedural and rendered by `data/layered_flow.py`:

- 64x64 RGB frames. Each scene is a textured background, moving with a camera-like motion (translation, small rotation and zoom, and a smooth non-rigid deformation), plus 2-6 foreground objects at different depths. The objects have random outlines and their own rotation, scaling, translation and smooth non-rigid deformation.
- Objects occlude and reveal the background and each other, and surfaces enter and leave the field of view. About 17-18% of frame-1 pixels have no visible match in frame 2. Their flow is still defined: the motion of the surface they belong to.
- Some objects are nearly textureless.
- Motion is up to about 17 px per component, with a mean magnitude of about 4 px.
- Every scene comes in two renderings that share geometry and flow:
  - `clean`: noise-free.
  - `final`: each frame independently gets colour gain and bias, a gamma change, uneven illumination, blur, fog and sensor noise, so brightness constancy between the frames no longer holds.

## Data Available To A Method

- **Training:** an unlimited stream of fresh scenes from the generator (`training_batch` in `data/layered_flow.py`, with any seed). The training budget below caps how many pairs a method may consume.
- **Public validation:** `data/flow_val.npz`, 256 scenes with images for both passes and ground truth (`flow`, `unmatched`). It is used for development, model selection and the train-side score.
- **Test images:** `data/flow_test.npz`, 512 further scenes with images only (`image1_clean`, `image2_clean`, `image1_final`, `image2_final`; uint8, channel-first `[N,3,64,64]`). Their ground truth is held out.

## Why It Matters

Dense flow is a core signal for video understanding, 3D reconstruction, frame interpolation and autonomous driving. The scenes are built to contain the hard cases of real benchmarks:
- motion boundaries,
- occlusions,
- large displacements relative to the image,
- textureless regions,
- photometric changes between frames.

## Success Criteria

Low endpoint error and low outlier rates on the held-out scenes, on both renderings, within the fixed training and model-size budget.
