# No-new-data validation suite: locked5 vs +strict3

All methods below use only the existing 48 episodes (no external data).
Verdict: **plus3_passes_no_new_data_suite_with_caveats**

## Checklist

                                  method                      status
          explore/confirm once (C tuned)                        done
       Wilson/Bayes posterior on confirm                        done
          LOO accuracy/AUC/Brier/logloss                        done
             Nested CV (outer5, inner C)                        done
                  .632 / .632+ bootstrap                        done
                Apparent vs LOO optimism                        done
             Multi-k stratified CV (3–8)                        done
             Calibration slope/intercept                        done
                   LOFO feature ablation                        done
    Bootstrap coefficient sign stability                        done
                  VIF / condition number                        done
             Learning curve (train-size)                        done
            Train label-noise robustness                        done
          Permutation feature importance                        done
       McNemar LOO paired locked vs plus                        done
Multi-model / split / noise / aug stress                       prior
                   External/new episodes impossible_without_new_data

## Core comparison

| Metric | locked5 | plus3 | Δ |
| --- | ---: | ---: | ---: |
| Confirm Acc | 0.765 | 0.941 | +0.176 |
| Bayes confirm mean [95%] | 0.737 [0.524,0.903] | 0.895 [0.727,0.986] | |
| LOO Acc | 0.896 | 0.896 | +0.000 |
| Nested CV Acc | 0.875 | 0.896 | +0.021 |
| .632 Acc | 0.861 | 0.901 | +0.040 |
| .632+ Acc | 0.856 | 0.899 | |
| Optimism (apparent−LOO) | 0.021 | 0.042 | |
| LOO Brier (↓better) | 0.116 | 0.118 | +0.002 |
| Calib slope/intercept | 0.099/0.532 | 0.241/0.533 | |
| Cond number (explore) | 2.2 | 3.7 | |
| LOO McNemar mid-p | — | — | p=1.000 (b=1, c=1) |

## Multi-k CV (plus3)

```
 k      acc       f1      auc  logloss
 3 0.916667 0.925926 0.920635 0.411128
 4 0.916667 0.925926 0.927690 0.399203
 5 0.895833 0.909091 0.936508 0.396770
 6 0.895833 0.909091 0.911817 0.410663
 8 0.895833 0.909091 0.910053 0.409576
```

## Plus3 LOFO ablation (Δ LOO Acc when removing feature)

```
                            removed  loo_acc     delta
             approach_track_err_std 0.854167 -0.041667
                carry_right_vy_mean 0.875000 -0.020833
novel_finger_sync_at_grasplift_mean 0.875000 -0.020833
                             (none) 0.895833  0.000000
                   lift_closure_std 0.895833  0.000000
              approach_speed_maxabs 0.895833  0.000000
           prop_retreat_burst_speed 0.895833  0.000000
           novel_lift_closure_slope 0.895833  0.000000
       novel_post_release_omega_max 0.895833  0.000000
```

## Plus3 coefficient sign stability (bootstrap)

```
                            feature  coef_mean  coef_std  sign_pos_freq  sign_neg_freq  stable_sign
             approach_track_err_std  -0.709335  0.642914          0.015          0.985         True
              approach_speed_maxabs  -0.338436  0.370302          0.020          0.980         True
                   lift_closure_std   0.412040  0.476440          0.990          0.010         True
                carry_right_vy_mean  -0.682930  0.718151          0.000          1.000         True
           prop_retreat_burst_speed   0.262491  0.369832          0.930          0.070         True
novel_finger_sync_at_grasplift_mean   0.304473  0.476467          0.945          0.055         True
           novel_lift_closure_slope   0.397892  0.407484          0.980          0.020         True
       novel_post_release_omega_max   0.307659  0.267657          0.955          0.045         True
```

## Plus3 VIF

```
                            feature  r2_others      vif
             approach_track_err_std   0.360003 1.562507
              approach_speed_maxabs   0.119697 1.135973
                   lift_closure_std   0.459325 1.849539
                carry_right_vy_mean   0.459930 1.851611
           prop_retreat_burst_speed   0.557637 2.260585
novel_finger_sync_at_grasplift_mean   0.340394 1.516057
           novel_lift_closure_slope   0.544750 2.196594
       novel_post_release_omega_max   0.504917 2.019865
```

## Impossible without new data

- True external/holdout episodes from a new collection batch
- Prospective online deployment monitoring
- Domain shift to a different robot/object set

Prior related artifacts: `locked_plus_strict3_validation/`, `locked_plus_strict3_robustness/`.
