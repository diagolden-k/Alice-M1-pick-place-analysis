# Final feature-count recommendation (k=3..9, add 6..8)

## Final choice

- **k = 5** (`k5_grow_from_k5`)
- Features (5):
  1. `carry_right_vy_mean`
  1. `approach_speed_maxabs`
  1. `approach_track_err_std`
  1. `lift_closure_std`
  1. `prop_retreat_burst_speed`

- LOO **0.896**, 5-fold **0.875**, TVT **0.893±0.103**
- .632 **0.870**, adversarial **0.854**
- Nested stability 5-fold **0.708**, soft Δ **0.167**
- Composite score **0.858**
- Runner-up: `k7_grow_from_k5` (k=7, score=0.858)
- Rule: score=0.35*LOO+0.25*TVT+0.25*.632+0.15*adv-0.15*softΔ; among within 0.015 of best score, choose smallest k on grow_from_k5/stable9 chain

## Curated grow_from_k5 / freq_prefix

           name  k  cv5_acc  loo_acc  tvt_acc_mean  tvt_acc_std                                                                                                                                                                                       features
 k3_freq_prefix  3 0.833333 0.812500      0.743333     0.128279                                                                                                                                  approach_speed_maxabs,approach_track_err_std,lift_closure_std
 k4_freq_prefix  4 0.833333 0.812500      0.803333     0.119675                                                                                                          approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release
 k5_freq_prefix  5 0.895833 0.875000      0.883333     0.118556                                                                                      approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean
k5_grow_from_k5  5 0.875000 0.895833      0.893333     0.103064                                                                                     carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed
 k6_freq_prefix  6 0.895833 0.875000      0.880000     0.107703                                                            approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std
k6_grow_from_k5  6 0.895833 0.895833      0.906667     0.085375                                                             carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed,prop_tilt_pitch_release
 k7_freq_prefix  7 0.895833 0.895833      0.893333     0.096379                                   approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std,prop_retreat_burst_speed
k7_grow_from_k5  7 0.895833 0.895833      0.893333     0.096379                                   carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed,prop_tilt_pitch_release,carry_right_track_err_std
 k8_freq_prefix  8 0.854167 0.875000      0.896667     0.091226               approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std,prop_retreat_burst_speed,carry_right_vz_mean
k8_grow_from_k5  8 0.854167 0.875000      0.896667     0.091226               carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed,prop_tilt_pitch_release,carry_right_track_err_std,carry_right_vz_mean
 k9_freq_prefix  9 0.875000 0.895833      0.900000     0.089443 approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std,prop_retreat_burst_speed,carry_right_vz_mean,lift_duration
k9_grow_from_k5  9 0.875000 0.895833      0.900000     0.089443 carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed,prop_tilt_pitch_release,carry_right_track_err_std,carry_right_vz_mean,lift_duration
        stable9  9 0.875000 0.895833      0.900000     0.089443 approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std,prop_retreat_burst_speed,carry_right_vz_mean,lift_duration

## Nested honest by k

                                  name  k           family  cv5_acc  feature_jaccard                                                                                                                                                                                       features
                   nested_stability_k3  3 nested_stability 0.666667         0.290000                                                                                                                                                                         approach_track_err_std
                   nested_stability_k4  4 nested_stability 0.687500         0.310476                                                                                                                                                                         approach_track_err_std
                   nested_stability_k5  5 nested_stability 0.708333         0.321429                                                                                                                                                     approach_track_err_std,carry_right_vy_mean
                   nested_stability_k6  6 nested_stability 0.708333         0.356667                                                                                                                                                     approach_track_err_std,carry_right_vy_mean
                   nested_stability_k7  7 nested_stability 0.708333         0.344141                                                                                                                                                     approach_track_err_std,carry_right_vy_mean
                   nested_stability_k8  8 nested_stability 0.729167         0.398228                                                                                                                           approach_track_err_std,carry_right_vy_mean,prop_retreat_burst_jspeed
                   nested_stability_k9  9 nested_stability 0.729167         0.399451                                                                                                                           approach_track_err_std,carry_right_vy_mean,prop_retreat_burst_jspeed
nested_best_subset_k3_from_stable9_cv5  3    nested_subset 0.729167         0.540000                                                                                                                                                                               lift_closure_std
nested_best_subset_k4_from_stable9_cv5  4    nested_subset 0.854167         0.453333                                                                                                                                                                               lift_closure_std
nested_best_subset_k5_from_stable9_cv5  5    nested_subset 0.854167         0.619048                                                                                                                                  approach_speed_maxabs,approach_track_err_std,lift_closure_std
nested_best_subset_k6_from_stable9_cv5  6    nested_subset 0.854167         0.590476                                                                                                                                  approach_speed_maxabs,approach_track_err_std,lift_closure_std
nested_best_subset_k7_from_stable9_cv5  7    nested_subset 0.854167         0.672222                                                                                                         approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed
nested_best_subset_k8_from_stable9_cv5  8    nested_subset 0.854167         0.800000                                                                                     approach_speed_maxabs,approach_track_err_std,carry_right_vy_mean,lift_closure_std,prop_retreat_burst_speed
nested_best_subset_k9_from_stable9_cv5  9    nested_subset 0.875000         1.000000 approach_speed_maxabs,approach_track_err_std,carry_right_track_err_std,carry_right_vy_mean,carry_right_vz_mean,lift_closure_std,lift_duration,prop_retreat_burst_speed,prop_tilt_pitch_release

## Stress table (k5..9)

           name  k  loo_acc  tvt_acc_mean  acc_632  adv_mean  nested_stab_cv5  soft_delta_cv5                                                                                                                                                                                       features
k5_grow_from_k5  5 0.895833      0.893333 0.870071  0.854167         0.708333        0.166667                                                                                     carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed
k6_grow_from_k5  6 0.895833      0.906667 0.867073  0.818750         0.708333        0.187500                                                             carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed,prop_tilt_pitch_release
 k6_freq_prefix  6 0.875000      0.880000 0.877675  0.820833         0.708333        0.187500                                                            approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std
k7_grow_from_k5  7 0.895833      0.893333 0.876688  0.864583         0.708333        0.187500                                   carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed,prop_tilt_pitch_release,carry_right_track_err_std
 k7_freq_prefix  7 0.895833      0.893333 0.876688  0.864583         0.708333        0.187500                                   approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std,prop_retreat_burst_speed
k8_grow_from_k5  8 0.875000      0.896667 0.868788  0.845833         0.729167        0.125000               carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed,prop_tilt_pitch_release,carry_right_track_err_std,carry_right_vz_mean
 k8_freq_prefix  8 0.875000      0.896667 0.868788  0.845833         0.729167        0.125000               approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std,prop_retreat_burst_speed,carry_right_vz_mean
        stable9  9 0.895833      0.900000 0.876501  0.852083         0.729167        0.145833 approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std,prop_retreat_burst_speed,carry_right_vz_mean,lift_duration

## Feature votes (enum-top + nested-subset intersections)

- `lift_closure_std`: 14
- `approach_track_err_std`: 12
- `approach_speed_maxabs`: 9
- `prop_retreat_burst_speed`: 9
- `carry_right_track_err_std`: 8
- `lift_duration`: 5
- `prop_tilt_pitch_release`: 5
- `carry_right_vy_mean`: 3
- `carry_right_vz_mean`: 3

## Artifacts

- `k_sweep_comparison.csv`
- `k5_to_k9_stress.csv`
- `final_feature_recommendation.json`
- `all_subsets_k*_loo.csv`
- `final_k_sweep.png`