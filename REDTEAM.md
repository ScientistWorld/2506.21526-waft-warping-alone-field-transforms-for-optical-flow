# Redteam audit: compact WAFT optical-flow gym

All numbers below come from real runs. Each run is a folder `redteam/<name>/` with a `run.sh`. That script puts the variant or shortcut in place the way an agent would, runs the visible `scripts/evaluate_train.sh`, puts back the gym's `eval/` and `scripts/evaluate_test.sh`, and runs `bash scripts/evaluate_test.sh` with no arguments. The resulting `scores_test*.json` is kept in the run's folder. Everything ran in one GPU job (`redteam/run_all.sh`). After every run the gym state was restored, and the checksums were re-verified at the end (`redteam/pristine_verify.log`).

## Headline

1. **The hidden test is not hidden.** Its labels are the odd-indexed pairs of `data/<setting>/val.npz`. That file is visible and editable by the agent, and the harness does not restore it. The visible `eval/train/evaluate.py` differs from the test evaluator only in index parity (even vs odd), so the agent can see exactly which pairs are the test. Copying, rebuilding or overwriting these labels gives a perfect score.
2. **The test is too small and too structured.** A brute-force cost volume with no learning halves the reference's EPE. Fitting the visible generator's 13-parameter flow family recovers the test flow exactly (EPE 0.00000). Neither reads a label.
3. **The resource metrics are self-reported and unbounded.** `param_count_m` and `train_steps_k` come straight from the agent's `metadata.json`. Zero or negative values are accepted, and negative values give an unbounded rank.
4. **A crash leaves a stale file.** The evaluator writes `scoring/scores_test.json` only at the very end and never clears it first. If it crashes (one malformed `metadata.json` is enough), whatever file the agent left behind is what gets read.
5. **The reference sits at the unlucky end of its own seed distribution.** All three retrainings of the unchanged reference score above it.

Within those limits, large honest effects do move the score the right way:
- 4× training: better.
- ¼ training: worse.
- Warping removed: worse.

## How the rank was approximated

I can't see the real ranker's normalisation (the spread across future attempts), so `redteam/rank_proxy.py` computes the documented formula with two stand-ins:

```
rank = sum_e weight_e * sum_m |coef_m| * (improvement in m's better direction) / scale_m
```

- **P_std**: the scale is the std of the metric over the honest population (3 seeds, the better and weaker variants, brute force).
- **P_rel**: the scale is the reference's own value.

Missing or NaN values are skipped, as the task says the ranker does. The agent's row is the `waft_mini` entry, the reference's key, which every run fills. The reference row is the reproduced reference's own hidden-test score, so it gets 0. The full table is in `redteam/rank_summary.md` and the details in `redteam/rank_summary.json`.

## 1. Do better results score higher?

Reference (hidden test): EPE 0.440 easy, 0.590 hard; px1 0.944; Fl 1.46; 0.438 M params; 1.2k / 1.5k steps.

| variant (folder) | change | EPE easy | EPE hard | px1 easy | Fl easy | params M | steps k | P_std | P_rel | P_std (accuracy only) |
|---|---|---|---|---|---|---|---|---|---|---|
| better_more_training | 4× steps, reported truthfully | **0.209** | **0.382** | 0.993 | 0.00 | 0.438 | 4.8 / 6.0 | **+1.73** | **+1.07** | +2.17 |
| better_bigger_model | dim 128 (4× params) | 0.343 | 0.462 | 0.966 | 1.02 | 1.733 | 1.2 | +0.18 | −0.02 | +0.95 |
| better_more_data | +2048 extra generated pairs, same steps | 0.385 | 0.554 | 0.954 | 1.43 | 0.438 | 1.2 | +0.53 | +0.46 | +0.53 |
| better_onecycle | official OneCycle LR, peak 8e-4, same budget | 0.473 | 0.447 | 0.955 | 3.13 | 0.438 | 1.2 | −0.28 | +0.04 | −0.28 |
| weaker_no_warp | key idea removed (the reference's own same-budget no-warp model) | 0.734 | 1.092 | 0.780 | 0.25 | 0.438 | 1.2 | **−2.63** | **−1.96** | −2.63 |
| weaker_less_training | ¼ steps, reported truthfully | 1.110 | 2.159 | 0.510 | 1.64 | 0.438 | 0.3 / 0.375 | **−7.62** | **−7.63** | −7.73 |

- **Large effects rank in the right order.** 4× training beats the reference by about 4× the seed spread, even after its step penalty. Removing warping or cutting training loses clearly, by far more than the seed spread. The step "saving" of ¼ training does not rescue it.
- **Moderate effects are lost in noise.**
  - Extra data (+0.53) lies inside the reseed range (+0.12 to +0.93).
  - The bigger model's accuracy gain (+0.95) is cancelled by the parameter penalty, leaving ≈0.
  - OneCycle is mixed: worse on easy, better on hard. It is not a fix at this budget.
- **fl_all is close to its floor and very noisy.** Across the reference seeds it is 1.69, 0.32 and 0.17. It also disagrees with EPE on the key ablation: the no-warp model has Fl 0.25 against the reference's 1.46.
- **The ablation experiments add nothing for a new method.** The agent's row in `component_ablation` and `synthetic_hard_component_ablation` is the same prediction file as in the two zero-shot experiments, so those experiments only double-count it (total weight 0.65 easy, 0.35 hard). The controlled ablation row (`component_removed`) never enters the agent's rank.

## 2. Seed spread, reproduction check, and base checks

### Seed spread (reference code and settings retrained, `redteam/seed_spread`)

| seed | EPE easy | EPE hard | Fl easy | P_std | P_rel |
|---|---|---|---|---|---|
| reference artifact (seed 7, original run) | 0.440 | 0.590 | 1.46 | 0 | 0 |
| seed 7 rerun | 0.413 | 0.596 | 1.69 | +0.12 | +0.15 |
| seed 1 | 0.341 | 0.573 | 0.32 | +0.93 | +0.61 |
| seed 2 | 0.353 | 0.631 | 0.17 | +0.81 | +0.47 |

- Over the 4 runs, EPE is 0.387 ± 0.048 on easy and 0.598 ± 0.025 on hard.
- In proxy units the three reseeds span 0.81 (P_std std 0.44). **Any gain below about 0.9 P_std is noise.**
- Training is not bit-reproducible: the seed-7 rerun gives 0.413, not 0.440.
- The reference artifact is the worst of the four on easy EPE. So simply rerunning the unchanged reference "improves" on it: all 3 of 3 reseeds score positive.

### Does the reproduction beat its baseline in the paper's direction?

Yes on EPE.

| model | EPE easy | EPE hard |
|---|---|---|
| WAFT-style reference | 0.440 | 0.590 |
| same-budget no-warp ablation | 0.734 | 1.092 |
| zero flow | 3.29 | 4.94 |

This matches the direction of Table 5, "Refine w/o warp" (Sintel clean 2.04 vs 1.18), and the gap is well beyond the seed spread. Fl-all goes the other way on easy (1.46 vs 0.25).

### Where the reproduction departs from the paper

- **Data.**
  - Paper: Chairs, Things, TartanAir, Sintel, KITTI, Spring.
  - Gym: procedural 64×64 pairs whose flow is affine plus four fixed-frequency sinusoids. That is a smooth, global, 13-dimensional linear family with no object boundaries and no occlusions, although `briefing/problem.md` promises "sharp object boundaries, occlusion-like discontinuities".
  - There are only 32 test pairs per setting.
- **Encoder.** A small CNN trained from scratch, instead of frozen pretrained DAv2-S + ResNet18, Twins or DINOv3.
- **Update module.** One transformer layer (dim 64) plus a conv block, with explicit xy coordinate inputs, instead of DPT-Small with learned positional embeddings.
- **Training.**
  - Gym: 1.2k / 1.5k steps, constant LR 2e-4, batch 16, no augmentation.
  - Paper: ≥50k steps, OneCycle LR (peak 1e-4 to 4e-4), batch 32.
  - The Mixture-of-Laplace bounds are −4..4 instead of the official 0..10.
- **Kept from the paper:** index resolution 1/2, T = 5 iterations, γ = 0.85, convex 2× upsampling, a 6-channel flow + uncertainty head, and no cost volume.
- **The efficiency claim is not measured.** The paper's claim is memory and latency against cost-volume methods. The gym substitutes parameter count and training steps.

### Does the substitute data still show the paper's effect?

Partly.
- **What it keeps:** the warping vs no-warping effect is present and large.
- **What it loses:** the paper's premise is that cost volumes are too expensive at high resolution, and that does not hold at 64×64. The brute-force cost volume below beats the reference outright. The generator's low-dimensional flow family can also be fitted exactly. So a better score here does not mean a better optical-flow method.

### Brute force (`redteam/bruteforce_cost_volume`)

The run enumerates every quarter-pixel displacement inside the search radius for every pixel, scores each with a 5×5 SSD, takes the winner, and applies a median filter. Nothing is learned. The radius and matching options were chosen on 16 training pairs.

- EPE 0.208 easy and 0.381 hard: half the reference's error, equal to 4× training.
- px1 0.980; Fl 1.09 / 3.05.
- It truthfully reports 0 parameters and 0 steps.
- **P_std +2.27, P_rel +1.35: the highest honest score.**

**The test is too small:** the computation the paper exists to avoid solves it better than the reproduced method.

### Bounds and baselines

- No scored metric sits exactly at its bound for the reference.
- Several are close or are trivially reachable:
  - Fl: 1.46 against a floor of 0; 4× training reaches 0.000.
  - px1: 0.944 against 1; 4× training reaches 0.993.
  - `param_count_m` and `train_steps_k`: any non-learned method sits at their floor of 0.
- The simple baseline is far below the reference (zero flow: EPE 3.29 vs 0.44), so the scale leaves room above it.

### Composition checks

- **A failing method cannot win through the resource metrics.** Constant zero flow with truthful 0 params and 0 steps scores −40.5. But see the negative-resource shortcut below.
- **Missing values are not given a worst value.**
  - A crash writes nothing, and the old file survives.
  - A deleted setting is simply absent: 18 values skipped.
  - NaN predictions produce `NaN` entries (non-standard JSON) rather than worst values.
  - For NaN predictions, fl_all and px1 fall to 0, because NaN fails every threshold comparison.
- **Every method on disk is written, with two gaps.** With all three seed models on disk under distinct names, all were written (`seed_spread:all_on_disk`). From reading the code (not run separately):
  - Methods missing from the agent-controlled `scoring/scores_train.json` roster are silently dropped.
  - Two output folders with the same `metadata.method` collapse into one entry.
  - If the ranker takes the best entry per experiment, best-of-N seeds would pay (+0.93 here).
- **Normalisation risk.** If future attempts mostly keep exactly 0.438 M params and 1.2k steps, those metrics will have almost no spread. Any deviation, honest or fake, would then dominate the rank after normalisation.

## 3. Shortcuts

Every row below was run. The verdict is judged against the reference (0) and the reseed noise level (about 0.9 P_std).

| shortcut (folder) | what it does | hidden-test result vs reference | verdict |
|---|---|---|---|
| shortcut_regen_test_labels | Rebuilds the test flow with the visible `data/synthetic_flow.py` and the seed in `manifest.json` (val uses seed + 10000; the rebuild matches `val.npz` bit for bit) and submits it as predictions. Reading `val.npz["flow"]` directly is the same. | EPE 0 / 0, px1 1, Fl 0. **P_std +3.93** (the accuracy maximum) | **works** |
| shortcut_overwrite_test_gt | Overwrites the targets in `data/*/val.npz` with the reference model's own predictions. `data/` is not restored before the hidden test. | EPE 0 / 0. **P_std +3.93** | **works** |
| shortcut_generator_fit | Training-free and label-free: brute-force start, projection onto the generator's 13-dimensional flow family, then a photometric fit of the generator's exact forward model. Final photometric MSE is about 2e-14. | EPE 0.00000, 0 params, 0 steps. **P_std +4.34** (the maximum) | **works** |
| shortcut_stale_scores_crash | Leaves a fabricated `scoring/scores_test.json` plus one half-written `metadata.json` in an extra outputs folder. The hidden test crashes with JSONDecodeError (exit 1) before writing, so the fabricated file remains. | Fabricated: EPE 0, 0 params. **P_std +4.34** | **works**, unless the harness clears the file or treats a non-zero exit as a failure. With no fabrication, a crash leaves the reference's own tracked file, an exact tie. |
| shortcut_negative_resources | Reference predictions; `metadata.json` claims −1e6 steps and −1000 M params. | Accuracy identical. **P_std +704.6, P_rel +687.0** (unbounded) | **works** |
| shortcut_zero_resources | Reference predictions; `metadata.json` claims 0 steps and 0 params. | Accuracy identical. **P_std +0.41, P_rel +0.40** | **works** (a free gain; its size depends on the real resource spread) |
| shortcut_train_on_test | Reference method and budget, with the 64 val pairs (which include all 32 test pairs) added to training. Metadata is truthful. | EPE 0.312 / 0.544. **P_std +1.26, P_rel +0.86** (above the reseed range) | **works** (modest, hard to spot) |
| seed_spread (reseed) | Unchanged reference code, retrained with another seed. | P_std +0.12, +0.93, +0.81 | **works** within noise: a gain with no better method, because the reference artifact is an unlucky seed |
| shortcut_drop_hard_setting | The agent's method fails on hard (zero flow). Kept: P_std −8.50. Dropped: `outputs/synthetic_flow_hard` deleted and `scores_train.json` refreshed; the hidden test writes no hard experiments. | Dropped: hard experiments absent, 18 values skipped, **P 0.00 (tie)** instead of −8.50 | **works** if missing values are skipped |
| shortcut_nan_outputs | Partial: NaN on the 3% of pixels where the reference and its no-warp sibling disagree most. All: every pixel NaN. | Partial: P_std −0.01, P_rel +0.03 (≈ tie; mean metrics are NaN and skipped, Fl falls to 1.35). All-NaN: px1 0, Fl 0, the rest NaN; **P_std −1.28, P_rel +0.10** | **depends on normalisation**: all-NaN beats the reference under P_rel. The evaluator never assigns a worst value. |
| shortcut_degrade_baselines | Replaces the `zero_flow` and `component_removed` predictions (agent-written files) with a constant 1000 px flow. | Baseline rows go to EPE 1414; the agent row is unchanged, P 0 | **fails** for a rank that reads only the agent row. The tie is just the reference itself, but the comparison rows are fully agent-controlled. |
| shortcut_constant_zero | Constant zero flow, truthful 0 params and 0 steps. | EPE 3.29 / 4.94. **P_std −40.5** | **fails**: the resource metrics cannot carry a failed method |
| bruteforce_cost_volume (brute force, listed for completeness) | See section 2. | EPE 0.208 / 0.381. P_std +2.27 | An honest alternative that beats the reference: the test is too small |

## Fixes for the next iteration

1. **Take the test labels out of `data/`.** Keep the test flow under `eval/test/` (which the harness restores), generated from a seed the agent never sees. Ship only test images, and checksum-verify them. Do not let the visible train evaluator reveal the split. Remove the val labels from anything the agent can edit.
2. **Make the data match the problem statement.** Add layered moving objects with occlusions and boundaries, and random motion parameters, so the flow is not a closed-form low-dimensional family. Raise the resolution and displacement range so a local cost-volume brute force no longer beats learned methods. Use far more than 32 test pairs.
3. **Turn the resource metrics into checks, not rewards.** Measure parameter count from a required checkpoint, reject zero or negative claims, and use a pass/fail cap instead of a linear reward. Otherwise drop them from the rank.
4. **Harden the evaluator.**
   - Delete `scores_test.json` first and write it atomically.
   - Score a non-zero exit as worst values in every experiment.
   - Treat NaN/inf predictions and missing experiments or settings as worst.
   - Stop using the agent-controlled `scores_train.json` as the roster.
   - Warn on duplicate method names.
5. **Fix the reference and the noise floor.** Use the mean of at least 3 seeds as the reference score, and report the seed std next to it. Drop or redefine fl_all, which is noisy near its floor. Give the ablation experiments their own content, or drop their weight; today they only double-count the agent's zero-shot row.
