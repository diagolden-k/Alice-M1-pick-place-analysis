# Remaining stress validations (no new data)

Covers: **smaller train / larger confirm**, **free feature selection**, **worst-case tails**.

## 1) Smaller train → larger confirm

```
feature_set  train_size  confirm_frac  mean   std   min   q05
    locked5        0.35          0.65 0.822 0.062 0.594 0.719
    locked5        0.40          0.60 0.841 0.063 0.690 0.722
    locked5        0.45          0.55 0.856 0.065 0.667 0.741
    locked5        0.50          0.50 0.859 0.056 0.708 0.790
    locked5        0.55          0.45 0.872 0.058 0.727 0.773
    locked5        0.65          0.35 0.882 0.079 0.647 0.706
      plus3        0.35          0.65 0.861 0.037 0.750 0.811
      plus3        0.40          0.60 0.866 0.060 0.655 0.790
      plus3        0.45          0.55 0.869 0.068 0.704 0.739
      plus3        0.50          0.50 0.878 0.056 0.750 0.790
      plus3        0.55          0.45 0.880 0.066 0.727 0.770
      plus3        0.65          0.35 0.906 0.069 0.765 0.824
```

## 2) Free feature selection vs frozen plus3

### Optimistic (select on all labels, then CV) — leaky upper bound
```
        feature_set         pool   k   acc                                                                                                                                                                                                        features  n_novel
   opt_full_pool_k5    full_pool 5.0 0.917                                                                            approach_track_err_std,novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,carry_right_vy_mean,novel_lift_closure_slope      3.0
opt_physics_pool_k5 physics_pool 5.0 0.917                                                                            approach_track_err_std,novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,carry_right_vy_mean,novel_lift_closure_slope      3.0
   opt_full_pool_k8    full_pool 8.0 0.875 approach_track_err_std,novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,carry_right_vy_mean,novel_lift_closure_slope,novel_palm_roll_place_std,novel_finger_sync_std,cand_post_open_joint_speed      5.0
opt_physics_pool_k8 physics_pool 8.0 0.875 approach_track_err_std,novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,carry_right_vy_mean,novel_lift_closure_slope,novel_palm_roll_place_std,novel_finger_sync_std,cand_post_open_joint_speed      5.0
```

### Nested honest (select inside each outer fold)
```
           feature_set         pool   k   acc  feature_jaccard  n_novel_mean
   nested_full_pool_k5    full_pool 5.0 0.792            0.381         0.440
nested_physics_pool_k5 physics_pool 5.0 0.792            0.381         0.480
   nested_full_pool_k8    full_pool 8.0 0.812            0.372         0.500
nested_physics_pool_k8 physics_pool 8.0 0.812            0.545         0.575
```

### Direct bakeoff on hard splits (train 40%)
```
    feature_set  mean   std   min   q05
   free_full_k8 0.659 0.077 0.517 0.559
free_physics_k8 0.716 0.075 0.552 0.566
 locked5_frozen 0.833 0.063 0.690 0.703
   plus3_frozen 0.865 0.048 0.724 0.800
```

## 3) Worst-case

### Lower tails (100 splits)
```
      axis feature_set  train_size  confirm_frac  n_train  n_confirm  seed  acc  f1   C   k pool features  n_novel  feature_jaccard fold_features  n_novel_mean  acc_mean  acc_std  acc_min  acc_q05  acc_q10  acc_q50  n_splits  m_remove_easiest  n_remain  bad_acc_mean  bad_acc_q05  bad_acc_min  good_acc_mean  good_acc_q05  n_confirm_target  n_eval
worst_tail     locked5        0.40           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.851    0.053    0.759    0.759    0.790    0.862     100.0               NaN       NaN           NaN          NaN          NaN            NaN           NaN               NaN     NaN
worst_tail       plus3        0.40           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.871    0.058    0.621    0.793    0.828    0.862     100.0               NaN       NaN           NaN          NaN          NaN            NaN           NaN               NaN     NaN
worst_tail     locked5        0.50           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.862    0.056    0.625    0.792    0.792    0.875     100.0               NaN       NaN           NaN          NaN          NaN            NaN           NaN               NaN     NaN
worst_tail       plus3        0.50           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.886    0.051    0.750    0.792    0.829    0.875     100.0               NaN       NaN           NaN          NaN          NaN            NaN           NaN               NaN     NaN
worst_tail     locked5        0.65           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.874    0.070    0.706    0.765    0.765    0.882     100.0               NaN       NaN           NaN          NaN          NaN            NaN           NaN               NaN     NaN
worst_tail       plus3        0.65           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.890    0.069    0.706    0.765    0.824    0.882     100.0               NaN       NaN           NaN          NaN          NaN            NaN           NaN               NaN     NaN
```

### Adversarial confirm search (200× train65)
- plus3 worst=0.647, median=0.882
- locked5 worst=0.647, median=0.882
- P(plus≥locked)=0.78, worst Δ=-0.118

### Remove easiest episodes then re-split
```
          axis feature_set  train_size  confirm_frac  n_train  n_confirm  seed  acc  f1   C   k pool features  n_novel  feature_jaccard fold_features  n_novel_mean  acc_mean  acc_std  acc_min  acc_q05  acc_q10  acc_q50  n_splits  m_remove_easiest  n_remain  bad_acc_mean  bad_acc_q05  bad_acc_min  good_acc_mean  good_acc_q05  n_confirm_target  n_eval
remove_easiest       plus3         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.886      NaN    0.706    0.732      NaN      NaN       NaN               0.0      48.0           NaN          NaN          NaN            NaN           NaN               NaN     NaN
remove_easiest     locked5         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.875      NaN    0.706    0.732      NaN      NaN       NaN               0.0      48.0           NaN          NaN          NaN            NaN           NaN               NaN     NaN
remove_easiest       plus3         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.906      NaN    0.750    0.812      NaN      NaN       NaN               4.0      44.0           NaN          NaN          NaN            NaN           NaN               NaN     NaN
remove_easiest     locked5         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.896      NaN    0.688    0.778      NaN      NaN       NaN               4.0      44.0           NaN          NaN          NaN            NaN           NaN               NaN     NaN
remove_easiest       plus3         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.855      NaN    0.714    0.746      NaN      NaN       NaN               8.0      40.0           NaN          NaN          NaN            NaN           NaN               NaN     NaN
remove_easiest     locked5         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.850      NaN    0.714    0.746      NaN      NaN       NaN               8.0      40.0           NaN          NaN          NaN            NaN           NaN               NaN     NaN
remove_easiest       plus3         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.849      NaN    0.615    0.650      NaN      NaN       NaN              12.0      36.0           NaN          NaN          NaN            NaN           NaN               NaN     NaN
remove_easiest     locked5         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.813      NaN    0.538    0.650      NaN      NaN       NaN              12.0      36.0           NaN          NaN          NaN            NaN           NaN               NaN     NaN
```

### Combined bad settings (C=10, no scaler, no class_weight, train40%)
```
                 axis feature_set  train_size  confirm_frac  n_train  n_confirm  seed  acc  f1   C   k pool features  n_novel  feature_jaccard fold_features  n_novel_mean  acc_mean  acc_std  acc_min  acc_q05  acc_q10  acc_q50  n_splits  m_remove_easiest  n_remain  bad_acc_mean  bad_acc_q05  bad_acc_min  good_acc_mean  good_acc_q05  n_confirm_target  n_eval
combined_bad_settings     locked5         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN       NaN      NaN      NaN      NaN      NaN      NaN       NaN               NaN       NaN         0.553        0.552        0.552          0.841         0.759               NaN     NaN
combined_bad_settings       plus3         NaN           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN       NaN      NaN      NaN      NaN      NaN      NaN       NaN               NaN       NaN         0.719        0.653        0.586          0.854         0.722               NaN     NaN
```

### Confirm-size continuum (plus3)
```
                  axis feature_set  train_size  confirm_frac  n_train  n_confirm  seed  acc  f1   C   k pool features  n_novel  feature_jaccard fold_features  n_novel_mean  acc_mean  acc_std  acc_min  acc_q05  acc_q10  acc_q50  n_splits  m_remove_easiest  n_remain  bad_acc_mean  bad_acc_q05  bad_acc_min  good_acc_mean  good_acc_q05  n_confirm_target  n_eval
confirm_size_continuum       plus3       0.750           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.895      NaN    0.750    0.750      NaN      NaN       NaN               NaN       NaN           NaN          NaN          NaN            NaN           NaN              12.0    50.0
confirm_size_continuum       plus3       0.667           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.898      NaN    0.750    0.812      NaN      NaN       NaN               NaN       NaN           NaN          NaN          NaN            NaN           NaN              16.0    50.0
confirm_size_continuum       plus3       0.583           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.870      NaN    0.714    0.762      NaN      NaN       NaN               NaN       NaN           NaN          NaN          NaN            NaN           NaN              20.0    50.0
confirm_size_continuum       plus3       0.500           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.897      NaN    0.750    0.792      NaN      NaN       NaN               NaN       NaN           NaN          NaN          NaN            NaN           NaN              24.0    50.0
confirm_size_continuum       plus3       0.417           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.873      NaN    0.643    0.786      NaN      NaN       NaN               NaN       NaN           NaN          NaN          NaN            NaN           NaN              28.0    50.0
confirm_size_continuum       plus3       0.333           NaN      NaN        NaN   NaN  NaN NaN NaN NaN  NaN      NaN      NaN              NaN           NaN           NaN     0.868      NaN    0.750    0.795      NaN      NaN       NaN               NaN       NaN           NaN          NaN          NaN            NaN           NaN              32.0    50.0
```

## Interpretation

1. Shrinking train / growing confirm **raises variance**; plus3 stays near locked5 on averages.
2. Free selection looks great when optimistic, but **nested honest accuracy drops** and feature Jaccard is unstable — this is why plus3 is frozen.
3. Worst-case splits exist (plus can dip), but catastrophic collapse shows up mainly under **deliberately bad settings**, not under the locked protocol.
4. Still impossible without new data: true external batch generalization.
