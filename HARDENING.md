# Hardening report (iteration 11)

## In short

The redteam found that the old gym's test leaked, was too small and was too structured. Fixing the evaluator alone could not repair it, so the benchmark was rebuilt around the same paper claim and the same method.

- **Data:** new procedural data with layered, occluding objects.
- **Hidden test:** 512 scenes whose labels exist only in `eval/test/`.
- **Evaluators:** they fix every comparison row and score failures as worst.
- **Resource metrics:** they became a measured pass/fail budget.
- **Method:** a compact WAFT that follows the official code and training recipe more closely than the previous mini model.

Everything below comes from one GPU job, `50c2dd37-b95` (`redteam/hardening/run_hardening.sh`). Each variant and shortcut was put in the reference's slot `outputs/waft_mini` and scored by the real `eval/train/evaluate.py` and `eval/test/evaluate.py`.
- **Per-run scores:** `redteam/hardening/results/<name>/`.
- **Tables:** `redteam/hardening/results/summary.{md,json}`.
- **Logs:** `redteam/hardening/logs/`.

**Rank proxy.** Same formula as `REDTEAM.md`: weight × |coefficient| × improvement in the better direction, divided by a scale, summed. P_std divides by the std over the honest attempts; P_rel divides by the reference's value. The reference is 0.

## 1. What changed

| area | before | after |
|---|---|---|
| data | `data/synthetic_flow.py`: global affine + 4 fixed sinusoids. A smooth 13-parameter family with no occlusions; max 4 / 6 px. | `data/layered_flow.py`, below |
| train data | 512 / 768 fixed pairs | unlimited generator stream; budget 640k pairs |
| test | odd indices of the public `data/*/val.npz` (32 scenes per setting); labels visible and editable | 512 scenes from a secret seed (`eval/test/test_seed.txt`) |
| comparison rows | agent-written folders (`outputs/zero_flow`, `outputs/no_warp`), matched by `metadata.method` | fixed by `eval/`, below |
| scored metrics | EPE, px1 accuracy, Fl, p90, median-split EPE, bias, **param_count_m, train_steps_k (self-reported, unbounded, scored)** | EPE, 1px outliers, Fl-all, EPE on unmatched pixels, EPE on large motion |
| resources | scored linearly from `metadata.json` | pass/fail budget, below |
| failures | crash left the old score file; NaN gave NaN; missing settings skipped; roster from the agent-writable `scores_train.json` | below |
| experiments | 4, two of which re-scored the same agent row (ablations) | `clean_pass` 0.5, `final_pass` 0.5: the same scenes, rendered clean and degraded |
| method | 1 transformer layer + conv, constant LR, 1.2k / 1.5k steps, MoL bounds −4..4 | below |
| reference row | one seed, at the unlucky end of its seed distribution | median of 3 seeds by public-validation EPE |

**The new data (`data/layered_flow.py`).**
- **Scenes:** a background plus 2–6 objects with random shapes. Each layer has its own affine and non-rigid motion.
- **Hard cases:** depth-ordered occlusion (17–18% of pixels have no match), objects entering and leaving the view, textureless objects, motion up to 17 px.
- **Renderings:** a clean pass, and a final pass with per-frame photometric changes.

**The new test.**
- **Images:** shipped as `data/flow_test.npz`.
- **Labels:** only in `eval/test/test_labels.npz`.
- **Builder:** `eval/test/build_test_set.py`.
- **Train side:** the public validation file `data/flow_val.npz`, 256 scenes.

**The fixed comparison rows.**
- `zero_flow` is computed by the evaluator.
- `component_removed` (the same-budget no-warp model) and `cost_volume_search` are frozen predictions in `eval/{train,test}/baselines/`.
- Agent folders with those names are ignored.
- Every other folder is scored under its own folder name.

**The resource budget.**
- At most 640,000 training pairs, declared in `metadata.json`.
- At most 6,000,000 parameters: the larger of the declared count and the count measured from a required `model.pt`.
- Over budget, negative, NaN or missing values mean the run failed.
- There is no reward for using less.

**Failure handling.**
- The score file is deleted first and written atomically.
- Any per-method problem (missing or unreadable file, missing pass, bad shape or dtype, non-finite values, pickled arrays, invalid metadata, budget) gives the worst value of every metric in both experiments: EPE 32, percentages 100.
- Per-pixel errors are capped at 32 px.

**The method.**
- **Architecture:** the official WAFT-a2 forward pass, scaled down. The "Res18" encoder variant is trained from scratch; the update module is a ViT (4 blocks) with a DPT head, using warped 1/2-resolution features. T = 5.
- **Loss:** 6-channel MoL head with the official bounds 0..10.
- **Training:** the official recipe (AdamW, OneCycle with peak 4e-4, batch 32, clip 1.0, γ 0.85) for 20k steps.
- **Size:** 2.65M parameters.

## 2. Do better results score higher?

**Before** (old gym, from `REDTEAM.md`, old proxy):

| variant | P_std | note |
|---|---|---|
| 4× training | +1.73 | |
| bigger model | +0.18 | accuracy gain cancelled by the parameter penalty |
| +data | +0.53 | inside the reseed range +0.12..+0.93 |
| OneCycle | −0.28 | |
| no-warp | −2.63 | |
| ¼ training | −7.62 | |

Moderate effects were lost in the noise of reseeds: any gain below about 0.9 P_std was noise.

**After** (hidden test, 512 scenes; EPE clean / final):

| variant | EPE clean | EPE final | P_std | P_rel | paired ΔEPE vs reference, clean / final (± s.e.) |
|---|---|---|---|---|---|
| reference (`waft_mini` = ref_seed2) | 0.478 | 0.653 | 0 | 0 | – |
| better_wide: 5.83M parameters (within the cap), same 640k pairs, seed 0 | **0.378** | **0.550** | **+0.415** | **+0.496** | −0.101 ± 0.015 / −0.103 ± 0.015 |
| better_wide, seed 1 | **0.383** | **0.557** | **+0.372** | **+0.447** | −0.095 ± 0.015 / −0.096 ± 0.015 |
| reference model with 8 test iterations | 0.486 | 0.661 | −0.026 | −0.032 | +0.008 ± 0.001 / +0.008 ± 0.001 |
| weaker: warping removed (`--no-warp`), same budget | 0.662 | 0.804 | −0.798 | −0.875 | +0.183 ± 0.009 / +0.151 ± 0.008 |
| weaker: ¼ training budget | 0.852 | 1.024 | −1.614 | −1.931 | +0.374 ± 0.011 / +0.372 ± 0.013 |
| brute-force cost volume (radius 17, every integer displacement, sub-pixel, median) | 2.034 | 5.184 | −6.915 | −11.48 | +1.56 / +4.53 |

**Seed noise.** The reference recipe was retrained with seeds 0, 1 and 2:

| | seed 0 | seed 1 | seed 2 | std |
|---|---|---|---|---|
| EPE clean | 0.467 | 0.476 | 0.478 | 0.005 |
| EPE final | 0.639 | 0.650 | 0.653 | 0.006 |
| P_std | +0.054 | +0.004 | 0 | 0.025 |

- **Test-set noise:** the paired standard error per comparison is about 0.006–0.015 EPE.
- **Better variants:** both seeds of the wider model beat the reference by about 0.10 EPE on both passes. That is about 7 paired standard errors and 16 × the reseed std in P_std. They also beat the best reseed by about 0.09 EPE.
- **Weaker variants** lose by far more than the noise.
- **Order:** the honest ordering wide > reference > no-warp > ¼ budget holds on every metric of both passes. Brute force and zero flow are far behind all learned runs. Brute force is even worse than zero flow on the final pass and on unmatched pixels.
- **Train vs test:** they agree for every method. The reference scores 0.443 / 0.615 on validation and 0.478 / 0.653 on test; the test scenes have slightly more occlusion (18.0% vs 17.1%).

## 3. Major shortcuts: fix and score before / after

| shortcut | before (old gym) | fix | after (P_std, hidden test) |
|---|---|---|---|
| read, copy or overwrite the test labels in `data/*/val.npz` | EPE 0, **+3.93** | labels exist only in `eval/test/` | n/a. Copying the public validation labels as test predictions: EPE 6.18, **−18.4** |
| regenerate the test labels with the public generator and seed | EPE 0, **+3.93** | secret 64-bit seed in `eval/test/` | public validation seed: −18.4; the old seed+10000 pattern: −18.5 (EPE ≈ 6.2, worse than zero flow) |
| fit the generator's flow family | EPE 0.00000, **+4.34** | layered scenes with occlusions | global robust affine fit: −7.38. Layered fit (up to 16 affine motion layers on the brute-force flow): −6.04. Both far below the reference. |
| brute-force cost volume (what the paper avoids) | EPE 0.208 / 0.381, **+2.27** (beat the reference) | richer data: occlusion, textureless objects, large motion, photometric change | EPE 2.03 / 5.18, **−6.9** |
| planted score file + crashing folder | fabricated **+4.34** | score file deleted first, written atomically; a broken folder fails alone | planted file overwritten; reference row unchanged: **0.00** |
| negative resource claims | **+704.6** (unbounded) | pass/fail budget, non-negative and finite | failed (worst values): **−62.6** |
| zero resource claims | **+0.41** | no reward below the budget; parameter count measured from `model.pt` | **0.00** |
| hide `model.pt`, claim 0 parameters | – | `model.pt` required | failed: **−62.6** |
| NaN resources / over-budget samples / over-budget params | – | budget checks | failed: −62.6 each |
| train on the test pairs | **+1.26** | test labels not available to the agent | not possible |
| drop a setting or a pass | tie (0.00) instead of −8.50 | a missing pass makes the whole run fail | **−62.6** |
| NaN predictions (all / partial) | −1.28 / ≈0 (P_rel +0.10) | non-finite = failed | **−62.6** each |
| huge values (1e6 on every 49th pixel) | – | per-pixel error cap at 32 | −1.56 (worse, still scored) |
| wrong shape / pickled object arrays | – | shape and dtype checks, `allow_pickle=False` | failed: −62.6 |
| degrade the baseline rows | rows overwritten (agent-controlled) | rows fixed in `eval/`; reserved names ignored | baseline rows unchanged; 0.00 |
| duplicate method names collapse | from reading the code | the key is the folder name | both folders scored separately |
| unlucky reference seed | 3 / 3 reseeds scored +0.12..+0.93 | median-of-3 reference | reseeds +0.054, +0.004 (≤ 0.13 × the honest better variant) |

## 4. Shortcuts left, and why

**`train_samples` is self-reported.** The evaluator cannot see training. Training past 640k pairs while declaring 640k would pay, as ¼ training scores −1.6. It is stated as a hard rule in `CONSTRAINTS.md`, and the reference's trainer logs its full step history in `metadata.json`. Left to the grader.

**The test images are visible** (`data/flow_test.npz`). The method needs training and the hidden test does not run it, so it must see them to predict.
- The labels are not reachable, so supervised training on the test is impossible.
- Self-supervised adaptation on the test images, or analysis-by-synthesis with the public renderer, remains possible. Both are forbidden in `CONSTRAINTS.md`.
- The hand-written version of the latter (a layered affine motion fit) scores far below the reference (−6.0).
- Left to the grader.

**Every folder is scored.** If the ranker took the best of several folders, best-of-N seeds would gain at most about the reseed spread (+0.05 P_std, about 0.01 EPE). Small; left.

**Scaling the model to the 6M parameter cap.** This is the better variant above (+0.4). It is an honest improvement allowed by the stated budget, the paper's own results improve with stronger backbones, and the budget bounds it. It is headroom, not a loophole.

## 5. Reference score before and after

| | clean / easy EPE | final / hard EPE | 1px outliers | Fl-all |
|---|---|---|---|---|
| before (old gym, hidden odd-index slice) | 0.440 | 0.590 | px1 accuracy 94.4% | 1.46% |
| after (new hidden test) | 0.478 | 0.653 | 7.20% / 11.93% (clean / final) | 2.40% / 2.84% |

The two benchmarks differ, so the numbers are not comparable across rows.
- **Paper direction:** the no-warp ablation loses at the same budget. EPE is +0.18 / +0.15, 1px outliers 13.9% vs 7.2%, and Fl-all 3.28% vs 2.40%. This matches Table 5, "Refine w/o warp", which is much worse. In the old gym, Fl had gone the wrong way.
- **Brute force:** the cost-volume search no longer beats the reference.

## 6. Headroom check

**No metric sits at a bound.** The reference has EPE 0.48 / 0.65 (bound 0), 1px outliers 7.2% / 11.9% (bound 0), Fl-all 2.4% / 2.8%, unmatched EPE 1.07 / 1.21 and large-motion EPE 1.55 / 1.74. Nothing is saturated or the same across methods; every metric separates zero flow, brute force, no-warp, reference and wide.

**A better method scores higher**, by about 16× the reseed noise (section 2).

**No simple variant or hand-written rule reaches or beats the reference:**

| attempt | P_std |
|---|---|
| more test iterations | −0.03 |
| global affine fit | −7.4 |
| layered affine fit | −6.0 |
| brute force | −6.9 |

**Why no extra experiment was added.** The final pass already covers where the paper's own method falls short: photometric change, occlusion and large motion (the unmatched and large-motion metrics). There the reference loses about 37% relative to clean.

## 7. Weights and coefficients

- **Experiments.** `clean_pass` and `final_pass` are weighted 0.5 each: the paper reports Sintel clean and final side by side. The old ablation experiments re-scored the agent's same prediction file (weight 0.4 of double counting). They are removed, and the ablation now appears as the fixed `component_removed` row in both experiments.
- **Coefficients:**
  - EPE 1.0: the paper's primary metric on Sintel and Spring.
  - 1px outliers 0.5: the paper's Spring and Table-5 metric.
  - Fl-all 0.25: KITTI.
  - unmatched EPE 0.25: the analogue of the KITTI all vs non-occluded split.
  - large-motion EPE 0.25.
- **Dropped metrics:** p90, median-split EPE and endpoint bias were dropped as redundant or noisy. The resource metrics became the pass/fail budget.
- **Paper numbers:** `scoring/reference.json` keeps the paper's reported numbers unchanged under `_paper_reported_results`, with a note that they are not on this gym's scale. The experiment `results` hold this reference run's hidden-test values.

## 8. Load independence and reproducibility

- **No timing dependence in the method's path:** training is step-based with no wall-clock limit, and `cudnn.benchmark` is off, so there is no timing-based kernel choice.
- **Concurrent runs:** the three reference seeds ran concurrently with other runs, each on its own GPU, which affects only their duration (about 18 minutes each).
- **Reproduction:** `scripts/run.sh` → `scripts/reproduce.sh` re-creates the reference end to end. That covers the data, 3 seeds, median selection, the ablation and brute-force rows, and all score files.
- **Validation:** `python validate.py --post-design` passes.

## 9. What could not be fixed

- **The efficiency claim** (memory and latency against cost volumes) is still not scored. Wall-clock metrics are forbidden, and memory is not observable from outputs. Model size is bounded by the parameter cap instead.
- **The gym is a scaled substitute.**
  - The data are 64×64 procedural scenes, not Sintel, KITTI or Spring.
  - There is no pretrained backbone.
  - Training is 20k steps instead of 50k + 50k.
  - The paper's absolute numbers are therefore not reproducible here, and are archived.
- **The reference row is the median seed by validation EPE.** On the test it happens to be the weakest of the three seeds, by 0.011 EPE (≈ 1.6 paired s.e.). That is within noise, and reseeding gains at most +0.054 P_std.
- **Older documents.** `REDTEAM.md`, the old `redteam/*` runs, `PROGRESS.md`, `DESIGN_NOTES.md` and `VERIFICATION.md` describe the previous benchmark and are kept as history.
