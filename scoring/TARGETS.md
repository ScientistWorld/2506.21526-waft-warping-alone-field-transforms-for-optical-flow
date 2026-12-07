# Evaluation Targets

Score development runs with `bash scripts/evaluate_train.sh` (public validation scenes, `scoring/scores_train.json`) or `bash scripts/evaluate.sh` (`scoring/scores.json`). The hidden test (`scripts/evaluate_test.sh`, `scoring/scores_test.json`) uses the same metrics on 512 held-out scenes. `bash scripts/reproduce.sh` regenerates the reference end to end.

## Primary: clean_pass

Dense flow on held-out layered scenes, noise-free rendering.

- **Primary metric:** `epe` (lower is better).
- **Supporting metrics:** `outlier_1px`, `fl_all`, `epe_unmatched`, `epe_large_motion` (all lower is better).
- **Reference (`waft_mini`, hidden test):** EPE 0.478, 1px outliers 7.20%, Fl-all 2.40%, unmatched EPE 1.065, large-motion EPE 1.546.
- **Comparison rows:**

  | row | EPE |
  |---|---|
  | `component_removed` | 0.662 |
  | `cost_volume_search` | 2.034 |
  | `zero_flow` | 4.354 |

## Primary: final_pass

The same scenes with independent photometric degradation of each frame.

- **Primary metric:** `epe` (lower is better).
- **Supporting metrics:** as above.
- **Reference (`waft_mini`, hidden test):** EPE 0.653, 1px outliers 11.93%, Fl-all 2.84%, unmatched EPE 1.208, large-motion EPE 1.741.
- **Comparison rows:**

  | row | EPE |
  |---|---|
  | `component_removed` | 0.804 |
  | `cost_volume_search` | 5.184 |
  | `zero_flow` | 4.354 |

## Constraint (both experiments)

- **Training pairs:** at most 640,000 (the reference uses exactly 640,000).
- **Learned parameters:** at most 6,000,000, measured from `model.pt` (the reference has 2,646,122).

A run that breaks either limit, or whose predictions are missing, mis-shaped or non-finite, scores as failed: the worst value of every metric in both experiments.
