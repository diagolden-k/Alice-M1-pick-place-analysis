# pool40 statistical significance (m=40)

N=48 (success=27, fail=21). Family = physics **pool40**.
Correction: BH-FDR & Holm across **40** tests.

## Counts @ α=0.05

- Welch raw/FDR/Holm: **24** / **23** / **3**
- MW raw/FDR/Holm: **27** / **26** / **1**
- Perm raw/FDR: **25** / **23**

### Welch FDR significant features

                     feature  cohens_d  welch_p  welch_p_fdr  in_stable9  in_k5
      approach_track_err_std -1.284734 0.000204     0.008164        True   True
         carry_right_vy_mean -1.037298 0.000596     0.011917        True   True
   prop_retreat_burst_jspeed  0.951232 0.001260     0.016806       False  False
    approach_joint_speed_std -1.001357 0.003282     0.017193       False  False
  cand_post_open_joint_speed  0.908881 0.003251     0.017193       False  False
    prop_retreat_burst_speed  0.901698 0.001844     0.017193        True   True
          grasp_acc_mag_mean  0.890711 0.003407     0.017193       False  False
             retreat_vy_mean  0.888595 0.003868     0.017193       False  False
   carry_right_track_err_std  0.848743 0.003706     0.017193        True  False
           grasp_acc_mag_rms  0.866033 0.004559     0.018237       False  False
      cand_post_open_vy_mean  0.856787 0.005424     0.019724       False  False
 approach_joint_speed_maxabs -0.897562 0.007648     0.020395       False  False
               lift_duration -0.856039 0.006789     0.020395        True  False
        grasp_joint_acc_mean  0.794538 0.007168     0.020395       False  False
            lift_closure_std  0.771866 0.007274     0.020395        True   True
         carry_right_vz_mean  0.850102 0.010209     0.025522        True  False
     prop_tilt_pitch_release  0.777225 0.011300     0.026587        True  False
         prop_open_dur_ratio  0.683878 0.014053     0.031228       False  False
       approach_speed_maxabs -0.824110 0.015340     0.032295        True   True
cand_open_duration_over_hold  0.652268 0.018432     0.034302       False  False
          prop_open_duration  0.651980 0.018866     0.034302       False  False
          cand_open_duration  0.651980 0.018866     0.034302       False  False
        prop_grasp_tight_std  0.671251 0.024567     0.042725       False  False

## stable9 under m=40 FDR/Holm

                  feature  cohens_d  welch_p  welch_p_fdr  welch_p_holm  mw_p_fdr  perm_p_fdr  sig_welch_fdr  sig_welch_holm  sig_mw_fdr
   approach_track_err_std -1.284734 0.000204     0.008164      0.008164  0.009383    0.013327           True            True        True
      carry_right_vy_mean -1.037298 0.000596     0.011917      0.023239  0.015469    0.013327           True            True        True
 prop_retreat_burst_speed  0.901698 0.001844     0.017193      0.068219  0.015469    0.013327           True           False        True
            lift_duration -0.856039 0.006789     0.020395      0.196872  0.017851    0.018657           True           False        True
      carry_right_vz_mean  0.850102 0.010209     0.025522      0.255225  0.015469    0.016355           True           False        True
carry_right_track_err_std  0.848743 0.003706     0.017193      0.122301  0.015469    0.016915           True           False        True
    approach_speed_maxabs -0.824110 0.015340     0.032295      0.337479  0.016738    0.016658           True           False        True
  prop_tilt_pitch_release  0.777225 0.011300     0.026587      0.271188  0.031836    0.025543           True           False        True
         lift_closure_std  0.771866 0.007274     0.020395      0.200702  0.031649    0.025543           True           False        True

- stable9 passing Welch FDR(m=40): ['approach_track_err_std', 'carry_right_vy_mean', 'prop_retreat_burst_speed', 'lift_duration', 'carry_right_vz_mean', 'carry_right_track_err_std', 'approach_speed_maxabs', 'prop_tilt_pitch_release', 'lift_closure_std']
- stable9 passing Welch Holm(m=40): ['approach_track_err_std', 'carry_right_vy_mean']

## k5 under m=40

                 feature  cohens_d  welch_p  welch_p_fdr  welch_p_holm  mw_p_fdr  sig_welch_fdr  sig_welch_holm  sig_mw_fdr
  approach_track_err_std -1.284734 0.000204     0.008164      0.008164  0.009383           True            True        True
     carry_right_vy_mean -1.037298 0.000596     0.011917      0.023239  0.015469           True            True        True
prop_retreat_burst_speed  0.901698 0.001844     0.017193      0.068219  0.015469           True           False        True
   approach_speed_maxabs -0.824110 0.015340     0.032295      0.337479  0.016738           True           False        True
        lift_closure_std  0.771866 0.007274     0.020395      0.200702  0.031649           True           False        True

- k5 passing Welch FDR(m=40): ['approach_track_err_std', 'carry_right_vy_mean', 'prop_retreat_burst_speed', 'approach_speed_maxabs', 'lift_closure_std']
- k5 passing Welch Holm(m=40): ['approach_track_err_std', 'carry_right_vy_mean']

## Interpretation

- m=40 is the natural family if features are chosen from physics pool40.
- Stricter than m=9 (stable9-only); milder than full ~267 library.
- Features that stay significant @ m=40 FDR are the most defensible univariate signals.

## Artifacts

- `pool40_significance.csv`
- `pool40_significance_summary.json`
- `pool40_significance.png`