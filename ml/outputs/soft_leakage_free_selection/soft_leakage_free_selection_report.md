# Soft-leakage–safe free selection: what works on small / heterogeneous data

작성: 2026-12-01 (Asia/Seoul)  
데이터: N=48, feature pool=389, physics-ok(label-blind)=149

## 1. 질문

1. **Soft leakage를 막으면서** 피처를 “자유롭게” 고를 수 있는가?  
2. **작은 N**·**이질적(서로 먼) 분할**에서도 **같은 피처가 반복 선택**되고 **예측이 유지**되려면 어떤 필터가 필요한가?

## 2. Soft leakage란 여기서 무엇인가

| 종류 | 정의 | 이 데이터에서 증상 |
| --- | --- | --- |
| Hard selection leakage | 평가 샘플 라벨로 피처를 고름 | 전역 top-\|d\| 후 CV ≈94% → nested ≈0.67–0.81 |
| Soft leakage | 같은 48개 배치 explore로 고른 뒤 같은 배치 confirm을 외부처럼 인용 | plus3 novel-3 게이트 |
| Optimistic free select | 전체 라벨로 한 번 고르고 CV | 아래 opt−nested gap |

**막는 원칙:** 피처 선택에 쓴 샘플 ⊆ 학습 세트. 최종 숫자는 선택에 안 쓴 confirm / nested outer만.

## 3. 비교한 선택 정책

| Policy | 규칙 (train 안에서만) |
| --- | --- |
| `d_only` | 전체 풀 top-\|d\| + corr prune |
| `stab_d` | bootstrap 선택빈도 × \|d\| |
| `physics_d` | 라벨-블라인드 물리 풀 + \|d\|≥0.4 |
| `physics_stab` | 물리 풀 + stab≥0.35 + \|d\| + prune |
| `physics_stab_univ` | 위 + 단변량 CV≥0.6 |
| `frozen_locked5` / `frozen_plus3` | 재선택 없음 (기준선) |

공통: LogReg balanced, C는 train에서만 튜닝, corr \|r\|<0.7.

## 4. 결과 요약

### 4.1 Nested 5-fold

```
 k            policy  acc_mean  acc_std  jaccard_mean                                                                                                                                                                                                                                                          top_freq
 5            d_only  0.788889 0.097626      0.380952                         approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_post_release_omega_max:0.60,carry_right_vy_mean:0.60,novel_lift_closure_slope:0.40,prop_retreat_burst_speed:0.20,cand_post_open_joint_speed:0.20,n_frames:0.20
 5            stab_d  0.813333 0.116195      0.363095              approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:0.60,novel_post_release_omega_max:0.40,carry_right_vy_mean:0.40,novel_finger_sync_std:0.40,cand_post_open_joint_speed:0.20,cand_post_open_vy_mean:0.20
 5         physics_d  0.788889 0.097626      0.380952           approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_post_release_omega_max:0.60,carry_right_vy_mean:0.60,novel_lift_closure_slope:0.40,prop_retreat_burst_speed:0.20,cand_post_open_joint_speed:0.20,cand_post_open_vy_mean:0.20
 5      physics_stab  0.811111 0.077936      0.418254       approach_track_err_std:1.00,novel_post_release_omega_max:0.80,novel_finger_sync_at_grasplift_mean:0.80,carry_right_vy_mean:0.60,novel_lift_closure_slope:0.60,cand_post_open_joint_speed:0.20,cand_post_open_vy_mean:0.20,novel_palm_roll_place_maxabs:0.20
 5 physics_stab_univ  0.808889 0.087036      0.461905 approach_track_err_std:1.00,novel_lift_closure_slope:1.00,novel_finger_sync_at_grasplift_mean:0.80,novel_post_release_omega_max:0.60,carry_right_vy_mean:0.40,cand_post_open_joint_speed:0.20,novel_post_release_speed_max:0.20,novel_palm_roll_place_maxabs:0.20
 5    frozen_locked5  0.875556 0.101932      1.000000                                                                                                                               approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 5      frozen_plus3  0.875556 0.101932      1.000000                                                                                                                               approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 8            d_only  0.808889 0.087036      0.371562                    novel_post_release_omega_max:1.00,approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:0.80,carry_right_vy_mean:0.60,novel_palm_roll_place_std:0.40,global_track_err_std:0.40,grasp_acc_mag_mean:0.40
 8            stab_d  0.791111 0.064176      0.343217                  approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:1.00,carry_right_vy_mean:0.80,novel_post_release_omega_max:0.40,novel_palm_roll_place_std:0.40,novel_finger_sync_std:0.40,carry_right_vz_mean:0.40
 8         physics_d  0.808889 0.107589      0.545051                  novel_post_release_omega_max:1.00,carry_right_vy_mean:1.00,approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:0.80,novel_palm_roll_place_std:0.80,novel_finger_sync_std:0.60,carry_right_vz_mean:0.40
 8      physics_stab  0.788889 0.074370      0.390183                  approach_track_err_std:1.00,novel_post_release_omega_max:1.00,carry_right_vy_mean:0.80,novel_lift_closure_slope:0.80,novel_finger_sync_at_grasplift_mean:0.80,approach_speed_maxabs:0.60,novel_palm_roll_place_std:0.40,carry_right_vz_mean:0.40
 8 physics_stab_univ  0.851111 0.087093      0.440808                      approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:1.00,carry_right_vy_mean:1.00,novel_lift_closure_slope:1.00,novel_post_release_omega_max:0.60,approach_speed_maxabs:0.40,lift_acc_mag_maxabs:0.40,novel_finger_sync_std:0.40
 8    frozen_locked5  0.875556 0.101932      1.000000                                                                                                                               approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 8      frozen_plus3  0.895556 0.094699      1.000000                      approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:1.00,novel_post_release_omega_max:1.00
```

### 4.2 Small-train (train 40%, seeds=24)

```
 k            policy  acc_mean  acc_q05  acc_min  jaccard_mean                                                                                                                                                                                                                                                   top_freq
 5            d_only  0.645115 0.527586 0.482759      0.054977        approach_track_err_std:0.58,novel_finger_sync_at_grasplift_mean:0.29,novel_post_release_omega_max:0.29,novel_finger_sync_rms:0.17,carry_right_vy_mean:0.12,novel_palm_roll_place_std:0.12,grasp_acc_mag_maxabs:0.12,cand_post_open_joint_speed:0.12
 5            stab_d  0.635057 0.487931 0.448276      0.063079           approach_track_err_std:0.46,carry_right_vy_mean:0.25,carry_right_vz_mean:0.21,novel_finger_sync_at_grasplift_mean:0.21,novel_post_release_omega_max:0.21,approach_speed_maxabs:0.17,novel_lift_closure_slope:0.17,novel_palm_roll_place_std:0.12
 5         physics_d  0.682471 0.556897 0.551724      0.105572  approach_track_err_std:0.71,novel_post_release_omega_max:0.38,carry_right_vy_mean:0.29,novel_finger_sync_at_grasplift_mean:0.29,cand_post_open_joint_speed:0.25,novel_palm_roll_place_maxabs:0.17,carry_right_vz_mean:0.17,novel_palm_roll_place_std:0.12
 5      physics_stab  0.699713 0.586207 0.551724      0.112847            approach_track_err_std:0.58,approach_speed_maxabs:0.33,carry_right_vy_mean:0.29,novel_post_release_omega_max:0.29,carry_right_vz_mean:0.25,novel_lift_closure_slope:0.25,novel_finger_sync_at_grasplift_mean:0.21,approach_joint_speed_rms:0.17
 5 physics_stab_univ  0.699713 0.556897 0.517241      0.146329                  approach_track_err_std:0.62,carry_right_vy_mean:0.46,novel_lift_closure_slope:0.38,carry_right_vz_mean:0.33,novel_finger_sync_at_grasplift_mean:0.33,novel_post_release_omega_max:0.25,approach_speed_maxabs:0.17,novel_place_az_min:0.17
 5    frozen_locked5  0.862069 0.763793 0.758621      1.000000                                                                                                                        approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 5      frozen_plus3  0.862069 0.763793 0.758621      1.000000                                                                                                                        approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 8            d_only  0.668103 0.522414 0.517241      0.068300 approach_track_err_std:0.67,novel_finger_sync_at_grasplift_mean:0.33,novel_post_release_omega_max:0.33,carry_right_vy_mean:0.21,novel_lift_closure_slope:0.21,novel_finger_sync_rms:0.21,cand_post_open_joint_speed:0.21,novel_palm_roll_place_maxabs:0.17
 8            stab_d  0.668103 0.551724 0.517241      0.076877                      approach_track_err_std:0.62,carry_right_vy_mean:0.33,novel_lift_closure_slope:0.33,carry_right_vz_mean:0.29,approach_speed_maxabs:0.29,novel_finger_sync_at_grasplift_mean:0.25,novel_post_release_omega_max:0.25,global_z_range:0.25
 8         physics_d  0.708333 0.586207 0.586207      0.145101          approach_track_err_std:0.75,novel_post_release_omega_max:0.54,carry_right_vy_mean:0.50,novel_finger_sync_at_grasplift_mean:0.42,novel_lift_closure_slope:0.38,cand_post_open_joint_speed:0.33,approach_speed_maxabs:0.29,carry_right_vz_mean:0.25
 8      physics_stab  0.714080 0.620690 0.620690      0.138957           approach_track_err_std:0.75,carry_right_vy_mean:0.54,novel_lift_closure_slope:0.46,approach_speed_maxabs:0.42,carry_right_vz_mean:0.38,novel_post_release_omega_max:0.33,novel_palm_roll_place_std:0.29,novel_finger_sync_at_grasplift_mean:0.25
 8 physics_stab_univ  0.706897 0.620690 0.620690      0.134829           approach_track_err_std:0.75,carry_right_vy_mean:0.54,approach_speed_maxabs:0.46,novel_lift_closure_slope:0.42,novel_finger_sync_at_grasplift_mean:0.38,carry_right_vz_mean:0.33,novel_post_release_omega_max:0.29,novel_palm_roll_place_std:0.21
 8    frozen_locked5  0.862069 0.763793 0.758621      1.000000                                                                                                                        approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 8      frozen_plus3  0.864943 0.758621 0.689655      1.000000               approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:1.00,novel_post_release_omega_max:1.00
```

### 4.3 Heterogeneous LODO (유사도 클러스터 leave-one-out)

```
 k            policy  acc_mean  acc_min  jaccard_mean                                                                                                                                                                                                                                                               top_freq
 5            d_only  0.735119 0.666667      0.203704           approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:0.75,novel_lift_closure_slope:0.50,novel_post_release_speed_max:0.25,novel_palm_tip_carry_mean:0.25,novel_palm_roll_carry_maxabs:0.25,novel_palm_roll_place_std:0.25,grasp_acc_mag_mean:0.25
 5            stab_d  0.766369 0.666667      0.408730                       approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:0.75,carry_right_vz_mean:0.50,novel_finger_sync_std:0.50,novel_palm_roll_carry_maxabs:0.25,novel_post_release_speed_max:0.25,cand_z_peak_frac:0.25
 5         physics_d  0.762897 0.666667      0.226852 approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:0.75,novel_post_release_omega_max:0.50,novel_lift_closure_slope:0.50,novel_post_release_speed_max:0.25,novel_palm_tip_carry_mean:0.25,novel_palm_roll_carry_maxabs:0.25,novel_palm_roll_place_std:0.25
 5      physics_stab  0.794147 0.750000      0.355820       approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:0.75,novel_lift_closure_slope:0.75,carry_right_vz_mean:0.50,novel_palm_roll_place_std:0.50,novel_post_release_omega_max:0.50,novel_post_release_speed_max:0.25,novel_palm_roll_carry_maxabs:0.25
 5 physics_stab_univ  0.856647 0.777778      0.316138                approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:0.75,novel_lift_closure_slope:0.75,carry_right_vz_mean:0.50,carry_right_vy_mean:0.50,novel_post_release_speed_max:0.25,novel_palm_roll_carry_maxabs:0.25,novel_palm_roll_place_std:0.25
 5    frozen_locked5  0.927083 0.833333      1.000000                                                                                                                                    approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 5      frozen_plus3  0.927083 0.833333      1.000000                                                                                                                                    approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 8            d_only  0.755952 0.666667      0.222955          approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:0.75,novel_post_release_omega_max:0.75,novel_lift_closure_slope:0.75,carry_right_vz_mean:0.50,novel_palm_roll_place_std:0.50,novel_post_release_speed_max:0.25,novel_palm_tip_carry_mean:0.25
 8            stab_d  0.749008 0.555556      0.290043                                  approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:0.75,carry_right_vz_mean:0.50,global_z_range:0.50,novel_finger_sync_std:0.50,carry_right_vy_mean:0.50,novel_post_release_omega_max:0.50
 8         physics_d  0.836806 0.708333      0.243157                approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:0.75,novel_post_release_omega_max:0.75,novel_lift_closure_slope:0.75,carry_right_vz_mean:0.50,novel_palm_roll_place_std:0.50,carry_right_vy_mean:0.50,novel_post_release_speed_max:0.25
 8      physics_stab  0.847222 0.750000      0.280098                         approach_track_err_std:1.00,novel_finger_sync_at_grasplift_mean:0.75,novel_lift_closure_slope:0.75,carry_right_vy_mean:0.75,carry_right_vz_mean:0.50,lift_acc_mag_maxabs:0.50,novel_palm_roll_place_std:0.50,novel_post_release_omega_max:0.50
 8 physics_stab_univ  0.821925 0.666667      0.287601                approach_track_err_std:1.00,carry_right_vy_mean:1.00,novel_finger_sync_at_grasplift_mean:0.75,novel_lift_closure_slope:0.75,carry_right_vz_mean:0.50,novel_palm_roll_place_std:0.50,novel_post_release_omega_max:0.50,novel_palm_roll_carry_maxabs:0.25
 8    frozen_locked5  0.927083 0.833333      1.000000                                                                                                                                    approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 8      frozen_plus3  0.937500 0.875000      1.000000                           approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:1.00,novel_post_release_omega_max:1.00
```

### 4.4 Optimistic − Nested gap (클수록 낙관)

```
 k            policy  acc_mean  nested_acc  opt_minus_nested
 5            d_only  0.915556    0.788889          0.126667
 5            stab_d  0.873333    0.813333          0.060000
 5         physics_d  0.915556    0.788889          0.126667
 5      physics_stab  0.848889    0.811111          0.037778
 5 physics_stab_univ  0.848889    0.808889          0.040000
 8            d_only  0.875556    0.808889          0.066667
 8            stab_d  0.873333    0.791111          0.082222
 8         physics_d  0.875556    0.808889          0.066667
 8      physics_stab  0.895556    0.788889          0.106667
 8 physics_stab_univ  0.895556    0.851111          0.044444
```

### 4.5 Double-holdout (select / tune / confirm 분리)

```
 k            policy  acc_mean  acc_q05  jaccard_mean                                                                                                                                                                                                                                            top_freq
 5            d_only  0.608333 0.541667      0.037500                     carry_right_vy_mean:0.25,novel_post_release_omega_max:0.25,novel_finger_sync_at_grasplift_mean:0.20,novel_finger_sync_mean:0.20,carry_right_vz_mean:0.15,novel_lift_closure_slope:0.15,novel_finger_sync_std:0.15,place_dz:0.10
 5            stab_d  0.604167 0.416667      0.042361            approach_track_err_std:0.25,novel_lift_closure_slope:0.25,novel_finger_sync_at_grasplift_mean:0.15,prop_grasp_tight_std:0.15,carry_right_vy_mean:0.15,novel_post_release_omega_max:0.15,carry_right_vz_mean:0.10,novel_place_az_min:0.10
 5         physics_d  0.670833 0.581250      0.071825 carry_right_vy_mean:0.40,novel_post_release_omega_max:0.30,approach_track_err_std:0.30,novel_palm_roll_place_std:0.25,novel_finger_sync_at_grasplift_mean:0.20,novel_finger_sync_mean:0.20,novel_lift_closure_slope:0.20,novel_finger_sync_std:0.20
 5      physics_stab  0.658333 0.500000      0.062500                                  carry_right_vy_mean:0.35,carry_right_vz_mean:0.35,approach_track_err_std:0.30,novel_lift_closure_slope:0.25,approach_speed_maxabs:0.20,novel_finger_sync_at_grasplift_mean:0.15,prop_vz_descent:0.15,place_dz:0.15
 5 physics_stab_univ  0.658333 0.500000      0.055556                           carry_right_vy_mean:0.40,approach_track_err_std:0.40,novel_lift_closure_slope:0.30,prop_vz_descent:0.15,novel_finger_sync_mean:0.15,approach_speed_maxabs:0.15,novel_post_release_omega_max:0.15,carry_right_vz_mean:0.15
 5    frozen_locked5  0.858333 0.750000      1.000000                                                                                                                 approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 5      frozen_plus3  0.858333 0.750000      1.000000                                                                                                                 approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 8            d_only  0.639583 0.581250      0.040824   approach_track_err_std:0.40,novel_post_release_omega_max:0.30,carry_right_vy_mean:0.25,novel_finger_sync_at_grasplift_mean:0.20,carry_right_vz_mean:0.20,novel_finger_sync_mean:0.20,novel_lift_closure_slope:0.20,novel_palm_roll_place_std:0.20
 8            stab_d  0.593750 0.458333      0.041722                       novel_lift_closure_slope:0.30,approach_track_err_std:0.25,novel_finger_sync_at_grasplift_mean:0.20,carry_right_vz_mean:0.20,carry_right_dz:0.20,prop_grasp_tight_std:0.15,approach_speed_maxabs:0.15,carry_right_vy_mean:0.15
 8         physics_d  0.660417 0.539583      0.087894    carry_right_vy_mean:0.50,approach_track_err_std:0.40,novel_post_release_omega_max:0.35,novel_lift_closure_slope:0.35,novel_finger_sync_at_grasplift_mean:0.30,carry_right_vz_mean:0.30,novel_finger_sync_std:0.30,novel_palm_roll_place_std:0.25
 8      physics_stab  0.650000 0.539583      0.073022         approach_speed_maxabs:0.35,carry_right_vy_mean:0.35,carry_right_vz_mean:0.35,approach_track_err_std:0.35,novel_lift_closure_slope:0.30,novel_palm_roll_place_std:0.25,cand_post_open_jerk_rms:0.20,novel_finger_sync_at_grasplift_mean:0.15
 8 physics_stab_univ  0.670833 0.539583      0.082015                        approach_track_err_std:0.50,carry_right_vz_mean:0.40,carry_right_vy_mean:0.35,approach_speed_maxabs:0.35,novel_lift_closure_slope:0.35,novel_post_release_omega_max:0.25,prop_vz_descent:0.20,approach_track_err_maxabs:0.20
 8    frozen_locked5  0.858333 0.750000      1.000000                                                                                                                 approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00
 8      frozen_plus3  0.887500 0.791667      1.000000        approach_track_err_std:1.00,approach_speed_maxabs:1.00,lift_closure_std:1.00,carry_right_vy_mean:1.00,prop_retreat_burst_speed:1.00,novel_finger_sync_at_grasplift_mean:1.00,novel_lift_closure_slope:1.00,novel_post_release_omega_max:1.00
```

### 4.6 종합 순위 (k=8)

```
           policy    score  composite_acc  composite_jaccard  opt_gap
     frozen_plus3 1.046375       0.896375           1.000000      NaN
   frozen_locked5 1.030760       0.880760           1.000000      NaN
physics_stab_univ 0.787027       0.762691           0.236313 0.044444
        physics_d 0.775240       0.753611           0.255300 0.066667
     physics_stab 0.756466       0.750048           0.220565 0.106667
           d_only 0.727852       0.718132           0.175910 0.066667
           stab_d 0.708132       0.700493           0.187965 0.082222
```

**순위표 최상위:** `frozen_plus3` — 다만 아래 §5.0처럼 **공정 우승이 아니다.**

## 5. 해석: 어떻게 걸러야 하는가

### 5.0 반론: “동결이 이긴 건 48개에 과적합( soft leakage ) 아닌가?”

**맞다. 그 비교만으로 동결이 ‘더 일반화된다’고 말하면 안 된다.**

| 팔 | 피처가 본 정보 | 평가가 공정한가 |
| --- | --- | --- |
| `frozen_plus3` / `locked5` | 이미 **이 48개**(또는 그 explore) 라벨로 골라 동결됨 | Confirm/CV는 계수만 새로 맞춰도, **피처 정체성 자체는 전 데이터 soft leakage** |
| nested / double-holdout **free** | **각 train(또는 SELECT) 조각만** 보고 고름 | 선택 누수는 막힘 → Acc가 낮아지는 것은 “정직한 소표본 선택 비용” |

따라서

```text
frozen Acc ≫ leakage-free free Acc
```

는

- ❌ “동결 모델이 과적합이 덜하다 / 외부에서도 이긴다”의 증거가 **아님**
- ✅ “같은 48개 안에서는, **이미 정보를 많이 본 피처셋**이 **정보를 적게 보고 고른 피처셋**보다 점수가 높다”는 **불공정 비교**의 결과임
- ✅ 동시에, leakage-free free의 낮은 점수·낮은 Jaccard는 “N=48에서 **매 분할마다 다시 고르면** 선택이 불안정하고 예측이 약하다”는 **별개의 사실**

한 줄로: **동결의 높은 숫자는 ‘우수함’과 ‘이 배치에 맞춘 과적합(선택 편향)’이 섞여 있다.**  
자유 선택의 낮은 숫자는 ‘못함’과 ‘누수 없는 소표본의 통계적 어려움’이 섞여 있다.  
둘을 빼서 “동결이 Δ=0.2 더 좋다”고 일반화 우위를 주장하면 **안 된다.**

#### 그럼 무엇을 믿으면 되는가?

1. **공정한 자유 선택끼리의 비교만** 신뢰  
   - 같은 nested/double-holdout 규칙 아래 `physics_stab_univ` > `d_only` 등  
   - 여기서 frozen을 우승자로 넣지 말 것.
2. **동결의 내부 점수**는 “후보 상한 / 이 배치 적합도”로만 인용  
   - soft leakage를 **인정**한 candidate.
3. **동결이 과적합인지 가르는 유일한 재판**  
   - **새 에피소드 배치**에 plus3를 a priori로 가져가, 거기서는 피처 재선택 없이 계수만 적합·1회 평가.  
   - 그때 free-from-scratch(새 배치 train에서만 선택)와 비교해야 “동결 vs 누수 없는 자유 선택”이 공정해짐.
4. **간접 단서 (과적합을 완전히 반박하진 못함)**  
   - plus3 계수 부호 안정, VIF 낮음, 물리 메커니즘 정합 → “순수 노이즈 암기”만은 아닐 가능성  
   - 하지만 이것도 **같은 분포 48개 안**의 안정성이라 외부 과적합을 기각하지 못함.

#### 비유

시험 범위를 **미리 보고 만든 문제은행(동결)** 으로 치면 점수가 높고,  
매 회 **일부 페이지만 보고 문제를 다시 뽑는 절차(누수 없는 자유 선택)** 로 치면 점수가 낮다.  
높은 쪽이 “실력이 좋다”가 아니라 **시험지를 더 많이 봤다**에 가깝다.

### 5.1 핵심 발견 (공정 해석으로 수정)

1. **Frozen vs leakage-free free 승패는 일반화 증거가 아니다** (§5.0). 동결 우위는 soft leakage와 구분되지 않는다.
2. **누수 없는 체제 안에서의 사실:** 자유 선택은 Acc ≈ **0.59–0.67**(double-holdout), Jaccard 매우 낮음 → N=48에서 **매회 재선택**은 불안정·저성능.  
   이건 “동결이 옳다”가 아니라 “**소표본에서는 선택 자체를 거의 하면 안 되거나, 사전 가설로 풀을 극단적으로 줄여야 한다**”는 뜻.
3. 자유 선택 **내부**에서는 **`physics_stab_univ` / `physics_stab`** 가 `d_only`보다 낫다.  
   - k=8 nested: univ **0.851** vs d_only 0.809  
   - optimistic gap: univ **+0.044** vs physics_stab +0.107 / d_only +0.067  
   - small-train q05: physics_stab **0.621** vs d_only 0.522
4. **`d_only`는 금지에 가깝다:** small-train Jaccard ≈ **0.05–0.07** → 이질/소표본에서 피처가 매번 바뀜.
5. Hetero에서 frozen이 또 높은 것 역시 §5.0과 같은 이유로 **외부 일반화 증명 아님**. free 중 physics_* > d_only 만 메커니즘 필터 근거로 사용.

### 5.2 Soft leakage를 구조적으로 막는 선택 파이프라인 (권고)

```text
0) 라벨 보기 전: tip-over 메커니즘 allowlist로 풀 고정 (physics_ok)
1) 데이터를 나눔:  SELECT  |  TUNE  |  CONFIRM   (또는 nested로 동등하게)
2) SELECT만: coverage → |d|≥τ → bootstrap stab≥σ → (univ/FDR) → corr prune → k=5~8
3) TUNE만: C / threshold
4) CONFIRM: 피처·하이퍼 동결 후 1회  (재선택 금지)
5) 외부 새 배치: shortlist를 a priori로 가져가 계수만 재학습
```

**작은 N 실무 규칙**

| 상황 | 권고 |
| --- | --- |
| 동결 vs 자유 선택 승패 인용 | **하지 말 것** (불공정; §5.0) |
| N≈50 대외 숫자 | 동결은 “후보”로만; **새 배치 a priori** 전엔 일반화 금지 |
| 같은 데이터에서 자유 선택 연구 | `physics_stab(_univ)` + **nested/double-holdout만** 보고; frozen을 우승 기준에서 제외 |
| train≤40% / 이질 세션 | d_only 금지, k≤8, stab 게이트 필수 |
| Soft leakage 재판 | 새 배치에서 frozen a priori vs 그 배치 train-only free select |

### 5.3 “일관적으로 선택”의 조작적 정의

통과 기준 제안 (이 실험 기반):

- fold/seed 간 feature Jaccard **≥ 0.35** (free) 또는 동결(=1.0)  
- optimistic−nested gap **≤ 0.05**  
- small-train q05 Acc **≥ 0.60**  
- double-holdout mean이 majority(~0.56)를 명확히 상회하면서 frozen 대비 큰 붕괴 없으면 “자유 선택 후보”, 아니면 **동결 유지**

현재 free 정책은 double-holdout에서 frozen 대비 **~0.20p 붕괴** → N=48에서는 **동결(plus3) 유지 + 외부 배치에서 a priori 검증**이 soft leakage를 막는 주전략.

## 6. Plus3와의 관계

Plus3 novel-3는 explore에 `physics + stab + FDR` 계열을 적용한 결과다.  
같은 배치에서 다시 자유롭게 고르면 soft leakage가 커지고, double-holdout이 그 대가를 보여 준다.  
**다음 단계:** plus3 8피처를 새 에피소드에 사전 등록하고 계수만 적합.

## 7. 산출물

`policy_comparison.png`, `nested_summary.csv`, `small_train_summary.csv`, `hetero_summary.csv`, `optimistic_gap.csv`, `double_holdout_summary.csv`, `policy_rank_k8.csv`
