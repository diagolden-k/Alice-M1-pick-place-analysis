# Tiny feature sets (k=3..5)

## Recommendation

- **1순위 고정 shortlist:** `k5_stable_top` (k=5) — stable9와 LOO/TVT 동급
  - Features: `carry_right_vy_mean`, `approach_speed_maxabs`, `approach_track_err_std`, `lift_closure_std`, `prop_retreat_burst_speed`
  - LOO **0.896**, 5-fold **0.875**, TVT **0.893±0.103**, perm p=0.010
- **2순위 (더 축소):** `k4_uni_lofo` — TVT 0.860, LOO 0.812 (k=3 임계치는 못 넘김)
- **k=3:** fixed ~0.75–0.81 / nested 5-fold **0.729**, nested LOO **0.604** → 성능·안정성 모두 하락
- Honest nested best-subset: k=4/5 → **0.854** (tiny-set 공정 상한에 가깝게 유지)

## Curated & enum fixed results

                  name  k                 protocol  cv5_acc  loo_acc  tvt_acc_mean  tvt_acc_std  perm_pvalue                                                                                                                                                                                       features
      enum_best_loo_k4  4 enum_best_loo_optimistic 0.854167 0.916667      0.903333     0.101598     0.009901                                                                                                     approach_track_err_std,lift_closure_std,carry_right_track_err_std,prop_retreat_burst_speed
      enum_best_loo_k5  5 enum_best_loo_optimistic 0.895833 0.895833      0.900000     0.089443     0.009901                                                                                       approach_track_err_std,lift_closure_std,carry_right_track_err_std,prop_retreat_burst_speed,lift_duration
               stable9  9                    fixed 0.875000 0.895833      0.900000     0.089443     0.009901 approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_tilt_pitch_release,carry_right_vy_mean,carry_right_track_err_std,prop_retreat_burst_speed,carry_right_vz_mean,lift_duration
         k5_stable_top  5                    fixed 0.875000 0.895833      0.893333     0.103064     0.009901                                                                                     carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std,prop_retreat_burst_speed
      enum_best_loo_k3  3 enum_best_loo_optimistic 0.812500 0.833333      0.836667     0.107961     0.009901                                                                                                                              approach_track_err_std,lift_closure_std,carry_right_track_err_std
k4_approach_carry_tilt  4                    fixed 0.833333 0.833333      0.803333     0.130341     0.009901                                                                                                       approach_track_err_std,approach_speed_maxabs,carry_right_vy_mean,prop_tilt_pitch_release
           k4_uni_lofo  4                    fixed 0.875000 0.812500      0.860000     0.111355     0.009901                                                                                                              carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std,lift_closure_std
               k3_lofo  3                    fixed 0.833333 0.812500      0.743333     0.128279     0.009901                                                                                                                                  lift_closure_std,approach_track_err_std,approach_speed_maxabs
           k3_uni_core  3                    fixed 0.791667 0.770833      0.783333     0.115710     0.009901                                                                                                                               carry_right_vy_mean,approach_speed_maxabs,approach_track_err_std
         k5_kinematics  5                    fixed 0.791667 0.750000      0.783333     0.115710     0.009901                                                                                             approach_track_err_std,approach_speed_maxabs,carry_right_vy_mean,carry_right_vz_mean,lift_duration
        k3_phase_cover  3                    fixed 0.770833 0.750000      0.770000     0.118743     0.009901                                                                                                                                       approach_track_err_std,carry_right_vy_mean,lift_duration

## Nested honest protocols

                                  name  k  cv5_acc  loo_acc  feature_jaccard                                                      features
nested_best_subset_k3_from_stable9_cv5  3 0.729167      NaN         0.540000                                              lift_closure_std
nested_best_subset_k4_from_stable9_cv5  4 0.854167      NaN         0.453333                                              lift_closure_std
nested_best_subset_k5_from_stable9_cv5  5 0.854167      NaN         0.619048 approach_speed_maxabs,approach_track_err_std,lift_closure_std
             nested_best_subset_k3_LOO  3      NaN 0.604167         0.337057                                                              
                 nested_topk_pool40_k3  3 0.666667      NaN         0.320000                                        approach_track_err_std
                 nested_topk_pool40_k4  4 0.645833      NaN         0.264762                                        approach_track_err_std
                 nested_topk_pool40_k5  5 0.625000      NaN         0.279762                                        approach_track_err_std

## Notes

- `enum_best_loo_*`는 전체 데이터 LOO로 부분집합을 고른 뒤 재평가 → **선택 낙관** 가능. 참고용.
- `nested_best_subset_*`는 fold train에서만 부분집합을 고르므로 tiny-set의 공정 하한에 가깝다.
- stable9 대비 k=3~5가 LOO/TVT에서 비슷하면 **더 작은 셋 우선**.

## Artifacts

- `tiny_feature_comparison.csv`
- `tiny_feature_summary.json`
- `stable9_all_subsets_k{3,4,5}_loo.csv`
- `tiny_feature_comparison.png`