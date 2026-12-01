# Audit test=60% >80%

```json
{
  "majority_baseline_full": 0.5625,
  "overlap_max": 0,
  "test60_logreg_mean": 0.8301724137931036,
  "test60_logreg_std": 0.08424378406090861,
  "majority_on_test_mean": 0.5517241379310345,
  "lift_vs_majority_mean": 0.27844827586206894,
  "frac_test_acc_gt_0.8": 0.625,
  "label_shuffle_null_mean": 0.5048275862068966,
  "label_shuffle_real_mean": 0.8327586206896552,
  "label_shuffle_p": 0.0297029702970297,
  "fixed_stable9_test_mean": 0.8301724137931036,
  "train_only_reselect9_test_mean": 0.7103448275862069,
  "soft_leakage_delta": 0.11982758620689671,
  "loo_stable9": 0.8958333333333334,
  "class_mean_sep_L2": 2.528530037889074,
  "best_univariate_loo": [
    [
      "carry_right_vy_mean",
      0.75
    ],
    [
      "approach_speed_maxabs",
      0.7291666666666666
    ],
    [
      "lift_closure_std",
      0.7083333333333334
    ],
    [
      "approach_track_err_std",
      0.6875
    ],
    [
      "prop_tilt_pitch_release",
      0.6875
    ]
  ],
  "issues_found": [
    "soft_feature_selection_leakage"
  ],
  "verdict": "plausible_but_stable9_has_soft_leakage",
  "explanation": [
    "Hard leakage (train/test index overlap): none.",
    "Majority baseline ~0.56; model lift is large (~0.25+), so 80% is not class-imbalance artifact.",
    "Label shuffle drops accuracy near chance => real feature-label dependence.",
    "Stable-9 were chosen using all 48 episodes (subset-stability), so mild soft leakage exists;",
    "train-only reselect still stays high if delta small; if delta large, part of the score is selection optimism.",
    "With only 9 physics features and strong univariate signal, small train can still separate tip-over classes."
  ]
}
```
