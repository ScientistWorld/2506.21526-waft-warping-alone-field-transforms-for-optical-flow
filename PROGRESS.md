# Progress

## What Works

- Paper analysis is complete for the core claim.
- `method/official` contains the official WAFT implementation cloned from the authors' repository.
- `method/mini_waft.py` implements a compact WAFT variant that preserves the paper's defining computation: no cost volume, feature-space warping using the current flow estimate, and recurrent transformer-based flow updates.
- `eval/evaluate_predictions.py` scores saved flow predictions without importing from `method/`.

## Results

- First compute-node run completed end-to-end, reaching `method_runs`, but did not support the core claim. With 300 steps on the initial synthetic setting, WAFT EPE was 6.834, zero-flow EPE was 6.745, and the no-warp ablation EPE was 6.836.
- The poor result indicates the scaled training task/model was underpowered rather than a runtime failure. The next run adds explicit positional channels to the compact DPT-style update and uses a smaller maximum displacement with a longer training budget.

## Remaining

- Run the stronger compact reproduction job.
- Inspect whether WAFT improves over zero-flow and no-warp baselines on EPE and Fl-all.
- If the WAFT run still does not clearly beat the baselines, continue adjusting scale/training budget while keeping feature-space warping and recurrent transformer updates intact.

## Issues

- Full paper-scale training uses very large datasets and long schedules, so the first reproduction run is scaled down to a deterministic procedural optical-flow benchmark.
- The login-node Python environment does not currently include NumPy, so only syntax checks could be run locally; package installation is handled by `environment/setup.sh` for the compute container.
- Audit fix on 2026-05-31: the synthetic pair generator now uses the same flow direction convention as WAFT-style backward feature warping, and the no-warp ablation uses the same initialization seed as the WAFT run.
- Environment fix on 2026-05-31: setup failed because `python -m uv` was unavailable. `environment/setup.sh` now uses the `uv` executable when present and falls back to `python3 -m pip`.
- Reproduction iteration on 2026-05-31: the first completed job showed near-zero-flow predictions. The compact update module now receives explicit normalized coordinates, matching the positional information available in transformer dense-prediction backbones, and the next job uses a smaller displacement range.

## Deviations from Paper

- **Datasets**: the paper trains on TartanAir, FlyingChairs, FlyingThings, KITTI, Sintel, HD1K, and Spring. The initial reproduction uses deterministic procedural image pairs with exact dense flow because the paper-scale datasets and schedules are too large for a first validation job.
- **Model scale**: the paper uses large pretrained encoders such as Twins, Depth Anything v2, and DINOv3 with a DPT-style update module. The initial reproduction uses a compact encoder and one-layer transformer update to fit the compute budget while preserving WAFT's computation: feature-space warping by current flow and recurrent updates without a cost volume.
- **Training schedule**: the paper uses tens to hundreds of thousands of steps. The initial job uses a smaller step budget to establish `method_runs` and, if the effect is clear, `core_claim` on the scaled benchmark.
