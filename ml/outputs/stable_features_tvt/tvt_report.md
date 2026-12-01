# Stable-feature Train/Val/Test validation

- Stable features (min subset sel freq ≥ 0.6): **9**
- Split: Train 60% / Val 20% / Test 20%, repeats=40

## Features

- `approach_speed_maxabs`
- `approach_track_err_std`
- `lift_closure_std`
- `prop_tilt_pitch_release`
- `carry_right_vy_mean`
- `carry_right_track_err_std`
- `prop_retreat_burst_speed`
- `carry_right_vz_mean`
- `lift_duration`

## Results by model

     model  test_acc_mean  test_acc_std  test_acc_median  val_acc_mean  train_acc_mean  gap_train_test_mean  gap_val_test_mean  test_f1_mean  n
    logreg         0.8600      0.115025              0.9        0.8950        0.933929             0.073929             0.0350      0.866414 40
svm_linear         0.8575      0.098417              0.9        0.9175        0.942857             0.085357             0.0600      0.865437 40
       knn         0.8150      0.121000              0.8        0.8350        1.000000             0.185000             0.0200      0.842117 40
   svm_rbf         0.7800      0.130482              0.8        0.8975        0.954464             0.174464             0.1175      0.813141 40

## LogReg feature-set comparison

{
  "stable_only": {
    "n_features": 9,
    "test_acc_mean": 0.86,
    "test_acc_std": 0.11357816691600547,
    "features": [
      "approach_speed_maxabs",
      "approach_track_err_std",
      "lift_closure_std",
      "prop_tilt_pitch_release",
      "carry_right_vy_mean",
      "carry_right_track_err_std",
      "prop_retreat_burst_speed",
      "carry_right_vz_mean",
      "lift_duration"
    ]
  },
  "physics17": {
    "n_features": 17,
    "test_acc_mean": 0.8550000000000001,
    "test_acc_std": 0.10476163419878483,
    "features": [
      "approach_track_err_std",
      "approach_joint_speed_std",
      "approach_speed_maxabs",
      "grasp_acc_mag_mean",
      "lift_duration",
      "carry_right_vy_mean",
      "carry_right_vz_mean",
      "retreat_vy_mean",
      "cand_open_duration",
      "cand_open_duration_over_hold",
      "prop_retreat_burst_jspeed",
      "prop_retreat_burst_speed",
      "prop_tilt_pitch_release",
      "prop_z_release",
      "prop_sparc_palm",
      "prop_open_dur_ratio",
      "prop_grasp_tight_std"
    ]
  },
  "pool40": {
    "n_features": 40,
    "test_acc_mean": 0.825,
    "test_acc_std": 0.09420721840708389,
    "features": [
      "approach_track_err_std",
      "approach_joint_speed_std",
      "approach_speed_maxabs",
      "grasp_acc_mag_mean",
      "lift_duration",
      "carry_right_vy_mean",
      "carry_right_vz_mean",
      "retreat_vy_mean",
      "cand_open_duration",
      "cand_open_duration_over_hold",
      "prop_retreat_burst_jspeed",
      "prop_retreat_burst_speed",
      "prop_tilt_pitch_release",
      "prop_z_release",
      "prop_sparc_palm",
      "prop_open_dur_ratio",
      "prop_grasp_tight_std",
      "approach_track_err_rms",
      "approach_joint_speed_maxabs",
      "approach_acc_mag_mean",
      "approach_jerk_mag_rms",
      "grasp_acc_mag_rms",
      "grasp_closure_std",
      "grasp_joint_acc_mean",
      "prop_grasp_tight_mean",
      "lift_vz_mean",
      "lift_closure_std",
      "carry_right_track_err_std",
      "carry_right_speed_mean",
      "place_dz",
      "place_vz_mean",
      "prop_tilt_roll_release",
      "prop_vz_descent",
      "retreat_speed_maxabs",
      "prop_retreat_burst_vy",
      "prop_open_duration",
      "cand_post_open_joint_speed",
      "cand_post_open_vy_mean",
      "cand_release_slope",
      "cand_approach_last_track_std"
    ]
  }
}
