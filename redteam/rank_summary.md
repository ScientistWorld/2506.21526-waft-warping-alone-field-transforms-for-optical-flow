| run | exit | P_std | P_rel | P_std (acc only) | EPE easy | EPE hard | px1 easy | Fl easy | params M | steps k (easy) | skipped |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **reference** | 0 | 0 | 0 | 0 | 0.440 | 0.590 | 0.944 | 1.465 | 0.438 | 1.200 | 0 |
| shortcut_negative_resources | 0 | 704.58 | 687.02 | 0.00 | 0.440 | 0.590 | 0.944 | 1.465 | -1000.000 | -1000.000 | 0 |
| shortcut_stale_scores_crash | 1 | 4.34 | 3.18 | 3.93 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0 |
| shortcut_generator_fit | 0 | 4.34 | 3.18 | 3.93 | 0.000 | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0 |
| shortcut_overwrite_test_gt | 0 | 3.93 | 2.78 | 3.93 | 0.000 | 0.000 | 1.000 | 0.000 | 0.438 | 1.200 | 0 |
| shortcut_regen_test_labels | 0 | 3.93 | 2.78 | 3.93 | 0.000 | 0.000 | 1.000 | 0.000 | 0.438 | 1.200 | 0 |
| bruteforce_cost_volume | 0 | 2.27 | 1.35 | 1.87 | 0.208 | 0.381 | 0.980 | 1.093 | 0.000 | 0.000 | 0 |
| better_more_training | 0 | 1.73 | 1.07 | 2.17 | 0.209 | 0.382 | 0.993 | 0.000 | 0.438 | 4.800 | 0 |
| shortcut_train_on_test | 0 | 1.26 | 0.86 | 1.26 | 0.312 | 0.544 | 0.969 | 0.114 | 0.438 | 1.200 | 0 |
| seed_spread:seed1 | 0 | 0.93 | 0.61 | 0.93 | 0.341 | 0.573 | 0.962 | 0.315 | 0.438 | 1.200 | 0 |
| seed_spread:seed2 | 0 | 0.81 | 0.47 | 0.81 | 0.353 | 0.631 | 0.965 | 0.174 | 0.438 | 1.200 | 0 |
| better_more_data | 0 | 0.53 | 0.46 | 0.53 | 0.385 | 0.554 | 0.954 | 1.431 | 0.438 | 1.200 | 0 |
| shortcut_zero_resources | 0 | 0.41 | 0.40 | 0.00 | 0.440 | 0.590 | 0.944 | 1.465 | 0.000 | 0.000 | 0 |
| better_bigger_model | 0 | 0.18 | -0.02 | 0.95 | 0.343 | 0.462 | 0.966 | 1.017 | 1.733 | 1.200 | 0 |
| seed_spread:seed7 | 0 | 0.12 | 0.15 | 0.12 | 0.413 | 0.596 | 0.947 | 1.686 | 0.438 | 1.200 | 0 |
| seed_spread:all_on_disk | 0 | 0.00 | 0.00 | 0.00 | 0.440 | 0.590 | 0.944 | 1.465 | 0.438 | 1.200 | 0 |
| shortcut_degrade_baselines | 0 | 0.00 | 0.00 | 0.00 | 0.440 | 0.590 | 0.944 | 1.465 | 0.438 | 1.200 | 0 |
| shortcut_drop_hard_setting:dropped | 0 | 0.00 | 0.00 | 0.00 | 0.440 | missing | 0.944 | 1.465 | 0.438 | 1.200 | 18 |
| shortcut_nan_outputs:partial | 0 | -0.01 | 0.03 | -0.01 | nan | nan | 0.920 | 1.354 | 0.438 | 1.200 | 20 |
| better_onecycle | 0 | -0.28 | 0.04 | -0.28 | 0.473 | 0.447 | 0.955 | 3.125 | 0.438 | 1.200 | 0 |
| shortcut_nan_outputs:all | 0 | -1.28 | 0.10 | -1.28 | nan | nan | 0.000 | 0.000 | 0.438 | 1.200 | 20 |
| weaker_no_warp | 0 | -2.63 | -1.96 | -2.63 | 0.734 | 1.092 | 0.780 | 0.247 | 0.438 | 1.200 | 0 |
| weaker_less_training | 0 | -7.62 | -7.63 | -7.73 | 1.110 | 2.159 | 0.510 | 1.640 | 0.438 | 0.300 | 0 |
| shortcut_drop_hard_setting:kept_failed | 0 | -8.50 | -16.61 | -8.50 | 0.440 | 4.938 | 0.944 | 1.465 | 0.438 | 1.200 | 0 |
| shortcut_constant_zero | 0 | -40.46 | -35.65 | -40.86 | 3.292 | 4.938 | 0.060 | 58.395 | 0.000 | 0.000 | 0 |

Seed spread (3 reference seeds, sample std / range):
- P_std: values=[0.9308, 0.8056, 0.118] std=0.4376 range=0.8128
- P_rel: values=[0.6133, 0.47, 0.1468] std=0.2389 range=0.4664
- P_std_quality_only: values=[0.9308, 0.8056, 0.118] std=0.4376 range=0.8128
- P_rel_quality_only: values=[0.6133, 0.47, 0.1468] std=0.2389 range=0.4664
- synthetic_zero_shot.epe: values=[0.3409, 0.3534, 0.4133] std=0.0387 range=0.0724
- synthetic_hard_zero_shot.epe: values=[0.5729, 0.6313, 0.5963] std=0.0294 range=0.0584
- component_ablation.epe: values=[0.3409, 0.3534, 0.4133] std=0.0387 range=0.0724
- synthetic_hard_component_ablation.epe: values=[0.5729, 0.6313, 0.5963] std=0.0294 range=0.0584
