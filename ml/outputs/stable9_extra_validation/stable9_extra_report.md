# Extra stable9 validation (no new data)

Verdict: **stable9_signal_present_but_optimistic_list**

## Why these checks

외부 holdout가 없을 때 stable9의 soft leakage·낙관 편향·분포 이동·피처 의존성을 같은 48 에피소드만으로 압박 테스트.

## 1. Nested stability (soft leakage 제거)

각 fold의 **train에서만** subset-stability로 9개 재선택 → test 평가.

- Fixed stable9: 5-fold **0.875**, LOO **0.896**
- Nested reselect: 5-fold **0.729**, LOO **0.750**
- Soft-leakage Δ (fixed−nested): 5-fold **0.146**, LOO **0.146**
- Nested fold feature Jaccard: **0.399**
- Mean overlap with global stable9: **0.600**
- CV5 intersection features: ['approach_track_err_std', 'carry_right_vy_mean', 'prop_retreat_burst_jspeed']

## 2. Bootstrap .632 / .632+

- Apparent Acc: **0.938**
- LOO-bootstrap Acc: **0.841**
- .632 Acc: **0.877**
- .632+ Acc: **0.877** (r=0.000)

## 3. LOFO / univariate LOO

### Drop one feature
                  dropped  accuracy       f1  delta_acc
                   (none)  0.895833 0.901961   0.000000
    approach_speed_maxabs  0.875000 0.884615  -0.020833
   approach_track_err_std  0.833333 0.851852  -0.062500
         lift_closure_std  0.812500 0.823529  -0.083333
  prop_tilt_pitch_release  0.895833 0.901961   0.000000
      carry_right_vy_mean  0.916667 0.923077   0.020833
carry_right_track_err_std  0.895833 0.901961   0.000000
 prop_retreat_burst_speed  0.895833 0.905660   0.000000
      carry_right_vz_mean  0.875000 0.888889  -0.020833
            lift_duration  0.875000 0.884615  -0.020833

### Single-feature LOO
                  feature  loo_acc   loo_f1
      carry_right_vy_mean 0.750000 0.769231
    approach_speed_maxabs 0.729167 0.754717
         lift_closure_std 0.708333 0.708333
   approach_track_err_std 0.687500 0.736842
  prop_tilt_pitch_release 0.687500 0.716981
 prop_retreat_burst_speed 0.687500 0.693878
carry_right_track_err_std 0.645833 0.638298
      carry_right_vz_mean 0.645833 0.653061
            lift_duration 0.645833 0.679245

## 4. Adversarial dissimilar splits

                            mean       std       min
kind                                                
adversarial_dissimilar  0.852083  0.091458  0.666667
random_stratified       0.866667  0.103017  0.583333

## 5. Feature-noise robustness

 noise_sigma_mult  cv5_acc_mean  cv5_acc_std
             0.00      0.875000     0.000000
             0.10      0.872222     0.021337
             0.25      0.859028     0.033456
             0.50      0.824306     0.033456
             1.00      0.750000     0.056673
             1.50      0.682639     0.083970

## 6. Prediction stability (bootstrap OOB votes)

- Mean vote agreement: **0.909**
- Frac episodes agreement≥0.8: **0.771**
- OOB majority Acc: **0.896**

## 7. Episode-order split (temporal proxy)

```json
{
  "train_early_test_late": {
    "accuracy": 0.9166666666666666,
    "f1": 0.9473684210526315,
    "n_train": 24,
    "n_test": 24,
    "train_success_rate": 0.375,
    "test_success_rate": 0.75
  },
  "train_late_test_early": {
    "accuracy": 0.7916666666666666,
    "f1": 0.6153846153846154,
    "n_train": 24,
    "n_test": 24,
    "train_success_rate": 0.75,
    "test_success_rate": 0.375
  }
}
```

## Notes

- soft leakage material: fixed−nested Δacc 5fold=0.146, LOO=0.146
- adversarial dissimilar TVT-like Acc=0.852 vs random=0.867
- bootstrap .632 Acc=0.877, .632+=0.877 (apparent=0.938)

## Artifacts

- `stable9_extra_summary.json`
- `nested_stability_folds.csv`
- `lofo_loo.csv`, `univariate_loo.csv`
- `adversarial_splits.csv`
- `noise_robustness.csv`
- `stable9_extra_validation.png`