# Combined feature bank validation (existing + novel)

- Existing: **299**, novel: **90**, combined: **389**

## 1) `novel_finger_sync_mean` vs `rms` — OK?

- |r(mean, rms)| = **0.933** → redundant for a small model
- |r(mean, at_grasplift)| = **0.876**, |r(rms, at_grasplift)| = **0.757**
- |d|: at_grasplift=1.261, rms=1.046, mean=0.996
- **Verdict: do not keep mean and rms together.** Prefer `at_grasplift_mean` (+ optionally `rms` as second sync feature). Drop `mean` from the ≤5 add-on.

### Locked add-on check (dedupe)

```
                                    set                                                                                                                                  features  confirm_acc  rep_acc_mean  rep_acc_std
                                locked5                                                                                                                                               0.764706      0.886275     0.071131
       locked5_plus_prev_top5_with_mean    novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,novel_finger_sync_rms,novel_lift_closure_slope,novel_finger_sync_mean     0.941176      0.878431     0.064319
    locked5_plus_deduped_top5_drop_mean novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,novel_lift_closure_slope,novel_palm_roll_place_std,novel_finger_sync_rms     0.941176      0.872549     0.068065
    locked5_plus_sync_at_grasplift_only                                                                                                       novel_finger_sync_at_grasplift_mean     0.882353      0.888235     0.065061
 locked5_plus_sync_at_grasplift_and_rms                                                                                 novel_finger_sync_at_grasplift_mean,novel_finger_sync_rms     0.941176      0.890196     0.065737
locked5_plus_sync_at_grasplift_and_mean                                                                                novel_finger_sync_at_grasplift_mean,novel_finger_sync_mean     0.941176      0.886275     0.058693
```

## 2) Full combined bank ranking

- Among global top-40 by |d|: **18/40** are novel
- Keep-strict on combined (|d|≥0.4 and max|r|<0.85 vs any other): **26** total, **10** novel

### Top 15

```
 rank                             feature   source    abs_d  max_abs_r_other               most_corr_other
    1              approach_track_err_std existing 1.284734         0.858068      approach_joint_speed_std
    2 novel_finger_sync_at_grasplift_mean    novel 1.261091         0.875806        novel_finger_sync_mean
    3        novel_post_release_omega_max    novel 1.217815         0.897254 novel_post_release_omega_mean
    4       novel_post_release_omega_mean    novel 1.054092         0.944464     prop_retreat_burst_jspeed
    5               novel_finger_sync_rms    novel 1.046101         0.968069         novel_finger_sync_std
    6                 carry_right_vy_mean existing 1.037298         0.848880                carry_right_dy
    7            novel_lift_closure_slope    novel 1.031633         0.744745       novel_lift_closure_drop
    8            approach_joint_speed_std existing 1.001357         0.858068        approach_track_err_std
    9              novel_finger_sync_mean    novel 0.995916         0.933091         novel_finger_sync_rms
   10           novel_palm_roll_place_std    novel 0.990190         0.857448      novel_palm_tip_place_std
   11               novel_finger_sync_std    novel 0.961467         0.968069         novel_finger_sync_rms
   12        novel_post_release_speed_max    novel 0.956245         0.799413 novel_post_release_speed_mean
   13           prop_retreat_burst_jspeed existing 0.951232         0.944464 novel_post_release_omega_mean
   14       novel_post_release_speed_mean    novel 0.935571         0.989887      prop_retreat_burst_speed
   15          cand_post_open_joint_speed existing 0.908881         0.954763      retreat_joint_speed_mean
```

### Optimistic full-data corr-prune shortlists

```
    pool  k  n_novel                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    features                           note
existing  5        0                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                    approach_track_err_std,carry_right_vy_mean,prop_retreat_burst_jspeed,cand_post_open_joint_speed,prop_retreat_burst_speed full_data_selection_optimistic
   novel  5        5                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,novel_lift_closure_slope,novel_palm_roll_place_std,novel_finger_sync_std full_data_selection_optimistic
combined  5        3                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        approach_track_err_std,novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,carry_right_vy_mean,novel_lift_closure_slope full_data_selection_optimistic
existing 10        0                                                                                                                                                                                                                                                                                                                                                                                                                                     approach_track_err_std,carry_right_vy_mean,prop_retreat_burst_jspeed,cand_post_open_joint_speed,prop_retreat_burst_speed,grasp_acc_mag_mean,retreat_vy_mean,lift_duration,carry_right_vz_mean,carry_right_track_err_std full_data_selection_optimistic
   novel 10       10                                                                                                                                                                                                                                                                                                                                                                                       novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,novel_lift_closure_slope,novel_palm_roll_place_std,novel_finger_sync_std,novel_finger_mean_rms,novel_omega_place_std,novel_palm_roll_place_rms,novel_palm_tip_carry_mean,novel_omega_carryplace_mean full_data_selection_optimistic
combined 10        5                                                                                                                                                                                                                                                                                                                                                                                                 approach_track_err_std,novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,carry_right_vy_mean,novel_lift_closure_slope,novel_palm_roll_place_std,novel_finger_sync_std,cand_post_open_joint_speed,prop_retreat_burst_speed,grasp_acc_mag_mean full_data_selection_optimistic
existing 25        0                                                                                                                             approach_track_err_std,carry_right_vy_mean,prop_retreat_burst_jspeed,cand_post_open_joint_speed,prop_retreat_burst_speed,grasp_acc_mag_mean,retreat_vy_mean,lift_duration,carry_right_vz_mean,carry_right_track_err_std,approach_speed_maxabs,lift_closure_mean,prop_tilt_pitch_release,lift_closure_std,prop_open_dur_ratio,grasp_track_err_mean,carry_right_joint_jerk_mean,prop_sparc_palm,global_z_range,retreat_joint_speed_std,place_dz,approach_joint_acc_std,place_frac,approach_joint_speed_rms,place_track_err_maxabs full_data_selection_optimistic
   novel 25       25 novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,novel_lift_closure_slope,novel_palm_roll_place_std,novel_finger_sync_std,novel_finger_mean_rms,novel_omega_place_std,novel_palm_roll_place_rms,novel_palm_tip_carry_mean,novel_omega_carryplace_mean,novel_post_release_vz_mean,novel_thumb_gap_std,novel_place_vz_min,novel_approach_closure_std,novel_omega_carry_maxabs,novel_omega_at_release,novel_release_index_frac,novel_palm_roll_carry_rms,novel_presecure_partial_close_max,novel_n_approach_closure_upcross,novel_has_regrasp,novel_place_az_min,novel_finger_mean_maxabs,novel_lift_vz_closure_corr,novel_palm_roll_carry_std full_data_selection_optimistic
combined 25        8                                                                            approach_track_err_std,novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,carry_right_vy_mean,novel_lift_closure_slope,novel_palm_roll_place_std,novel_finger_sync_std,cand_post_open_joint_speed,prop_retreat_burst_speed,grasp_acc_mag_mean,retreat_vy_mean,novel_finger_mean_rms,lift_duration,carry_right_vz_mean,carry_right_track_err_std,approach_speed_maxabs,lift_closure_std,novel_omega_place_std,prop_open_dur_ratio,grasp_track_err_mean,carry_right_joint_jerk_mean,prop_sparc_palm,global_z_range,novel_palm_roll_place_rms,retreat_joint_speed_std full_data_selection_optimistic
```

## 3) Honest selection: existing-only vs combined

### Nested 5-fold top-k (|d| + corr prune 0.70 on train only)

```
    pool  k  nested_acc  nested_f1  feature_jaccard  novel_frac_mean
existing  5    0.666667   0.703704         0.212302             0.00
combined  5    0.791667   0.821429         0.380952             0.44
existing 10    0.687500   0.736842         0.261088             0.00
combined 10    0.791667   0.821429         0.357418             0.46
```

### Explore → confirm (select on explore only)

```
          pool  k  n_novel  confirm_acc  confirm_f1                                                                                                                                                                                                                                                                               features
      existing  5        0     0.705882    0.666667                                                                                                                                                                                           carry_right_vy_mean,grasp_speed_rms,approach_track_err_std,lift_closure_mean,grasp_speed_std
      combined  5        2     0.764706    0.750000                                                                                                                                                            carry_right_vy_mean,novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,grasp_speed_rms,approach_track_err_std
         novel  5        5     0.823529    0.842105                                                                                                                                          novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,novel_finger_mean_mean,novel_lift_closure_slope,novel_palm_roll_place_maxabs
      existing 10        0     0.705882    0.666667                                                                    carry_right_vy_mean,grasp_speed_rms,approach_track_err_std,lift_closure_mean,grasp_speed_std,carry_right_track_err_std,prop_retreat_burst_speed,carry_right_vz_mean,retreat_joint_speed_maxabs,global_track_err_std
      combined 10        6     0.764706    0.750000                                 carry_right_vy_mean,novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,grasp_speed_rms,approach_track_err_std,novel_finger_mean_mean,novel_lift_closure_slope,grasp_speed_std,novel_palm_roll_place_maxabs,novel_post_release_speed_mean
         novel 10       10     0.705882    0.761905 novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,novel_finger_mean_mean,novel_lift_closure_slope,novel_palm_roll_place_maxabs,novel_post_release_speed_mean,novel_finger_sync_rms,novel_omega_at_release,novel_palm_roll_carry_maxabs,novel_n_approach_closure_upcross
locked5_frozen  5        0     0.764706    0.750000                                                                                                                                                                             approach_track_err_std,approach_speed_maxabs,lift_closure_std,carry_right_vy_mean,prop_retreat_burst_speed
```

### Repeated holdout selection (30×)

```
          pool  k  acc_mean  acc_std  acc_q05  acc_q50  acc_q95  novel_frac_mean
      existing  5  0.654902 0.085559 0.529412 0.647059 0.823529         0.000000
      combined  5  0.717647 0.092884 0.588235 0.735294 0.855882         0.466667
      existing 10  0.696078 0.110658 0.529412 0.705882 0.882353         0.000000
      combined 10  0.745098 0.098820 0.614706 0.735294 0.914706         0.470000
locked5_frozen  5  0.886275 0.071131 0.758824 0.882353 1.000000         0.000000
```

## Recommendation

- Combined-bank fishing can surface novel features, but **reopens selection leakage** relative to frozen locked5.
- For a safe next step: keep locked5; add **deduped** novel set:

  - `novel_finger_sync_at_grasplift_mean`
  - `novel_post_release_omega_max`
  - `novel_lift_closure_slope`
  - `novel_palm_roll_place_std`
  - `novel_finger_sync_rms`

Artifacts under `ml/outputs/combined_feature_bank_validation/`.
