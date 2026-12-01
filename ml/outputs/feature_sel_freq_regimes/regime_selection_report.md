# Feature selection frequency: fine vs heterogeneous splits

- Episodes=48, pool40, select k=15, corr prune ≥0.7
- Fine protocols: fine_kfold_6, fine_kfold_8, fine_kfold_12, fine_kfold_16, fine_train_25pct, fine_train_30pct, fine_train_40pct, fine_loo
- Hetero protocols: hetero_groupk_4, hetero_groupk_6, hetero_far_nn_k16, hetero_far_nn_k24, hetero_highdist_test30, hetero_highdist_test40

## Protocol summary

              protocol regime  n_folds_ok  mean_n_train  mean_n_test  test_acc_mean  test_acc_std  selection_jaccard_mean  selection_jaccard_std
          fine_kfold_6   fine           6          40.0          8.0       0.937500      0.095470                0.588712               0.123618
          fine_kfold_8   fine           8          42.0          6.0       0.916667      0.117851                0.704187               0.109663
         fine_kfold_12   fine          12          44.0          4.0       0.875000      0.161374                0.762736               0.124765
         fine_kfold_16   fine          16          45.0          3.0       0.895833      0.194320                0.738205               0.093071
      fine_train_25pct   fine          50          12.0         36.0       0.735556      0.057532                0.280916               0.087567
      fine_train_30pct   fine          50          14.0         34.0       0.737647      0.070549                0.296554               0.087358
      fine_train_40pct   fine          50          19.0         29.0       0.771724      0.081277                0.325495               0.100963
              fine_loo   fine          48          47.0          1.0            NaN           NaN                0.872434               0.082163
       hetero_groupk_4 hetero           4          36.0         12.0       0.661458      0.125325                0.444976               0.085491
       hetero_groupk_6 hetero           6          40.0          8.0       0.723363      0.140049                0.555685               0.117182
     hetero_far_nn_k16 hetero          48          16.0          1.0            NaN           NaN                0.308169               0.104604
     hetero_far_nn_k24 hetero          48          24.0          1.0            NaN           NaN                0.385158               0.112047
hetero_highdist_test30 hetero          40          33.0         15.0       0.806667      0.085375                0.513775               0.117295
hetero_highdist_test40 hetero          40          28.0         20.0       0.786250      0.084400                0.441766               0.101644

## Strong consensus (min≥0.60 in BOTH fine and hetero)

approach_track_err_std, approach_speed_maxabs

## Consensus (min≥0.50 in BOTH regimes)

approach_track_err_std, approach_speed_maxabs, lift_closure_std, prop_retreat_burst_speed

## Prior stable-9 overlap

- in consensus: approach_speed_maxabs, approach_track_err_std, lift_closure_std, prop_retreat_burst_speed
- missing from consensus: carry_right_track_err_std, carry_right_vy_mean, carry_right_vz_mean, lift_duration, prop_tilt_pitch_release
- new consensus not in prior stable-9: (none)

## Fine-stable but hetero-fragile

(none)

## Hetero-stable but fine-fragile

carry_right_vy_mean, carry_right_vz_mean

## Top features

                     feature  mean_fine  min_fine  mean_hetero  min_hetero  mean_all  min_all  consensus_fine_hetero  strong_consensus  prior_stable9
      approach_track_err_std   0.885000  0.620000     0.950000    0.791667  0.912857 0.620000                      1                 1              1
       approach_speed_maxabs   0.940000  0.780000     0.871528    0.729167  0.910655 0.729167                      1                 1              1
            lift_closure_std   0.886042  0.740000     0.768056    0.583333  0.835476 0.583333                      1                 0              1
    prop_retreat_burst_speed   0.798438  0.560000     0.783333    0.666667  0.791964 0.560000                      1                 0              1
         carry_right_vy_mean   0.802500  0.340000     0.861806    0.687500  0.827917 0.340000                      0                 0              1
         carry_right_vz_mean   0.817083  0.460000     0.758333    0.687500  0.791905 0.460000                      0                 0              1
   carry_right_track_err_std   0.780208  0.480000     0.775694    0.562500  0.778274 0.480000                      0                 0              1
     prop_tilt_pitch_release   0.768125  0.460000     0.744444    0.562500  0.757976 0.460000                      0                 0              1
   prop_retreat_burst_jspeed   0.746146  0.280000     0.714583    0.354167  0.732619 0.280000                      0                 0              0
               lift_duration   0.739167  0.260000     0.637500    0.437500  0.695595 0.260000                      0                 0              1
  cand_post_open_joint_speed   0.687500  0.440000     0.666667    0.437500  0.678571 0.437500                      0                 0              0
             retreat_vy_mean   0.661250  0.460000     0.569444    0.375000  0.621905 0.375000                      0                 0              0
         prop_open_dur_ratio   0.631771  0.380000     0.498611    0.333333  0.574702 0.333333                      0                 0              0
             prop_sparc_palm   0.537708  0.360000     0.583333    0.395833  0.557262 0.360000                      0                 0              0
        prop_grasp_tight_std   0.537708  0.400000     0.521528    0.354167  0.530774 0.354167                      0                 0              0
                    place_dz   0.467604  0.125000     0.550694    0.500000  0.503214 0.125000                      0                 0              0
          grasp_acc_mag_mean   0.620000  0.280000     0.291667    0.000000  0.479286 0.000000                      0                 0              0
        grasp_joint_acc_mean   0.157812  0.000000     0.418056    0.275000  0.269345 0.000000                      0                 0              0
      cand_post_open_vy_mean   0.232917  0.083333     0.290972    0.166667  0.257798 0.083333                      0                 0              0
           grasp_acc_mag_rms   0.159792  0.020833     0.378472    0.225000  0.253512 0.020833                      0                 0              0
       prop_grasp_tight_mean   0.200625  0.020833     0.266667    0.166667  0.228929 0.020833                      0                 0              0
        retreat_speed_maxabs   0.160000  0.000000     0.210417    0.000000  0.181607 0.000000                      0                 0              0
               place_vz_mean   0.130000  0.000000     0.218750    0.100000  0.168036 0.000000                      0                 0              0
           grasp_closure_std   0.137500  0.000000     0.136111    0.000000  0.136905 0.000000                      0                 0              0
cand_approach_last_track_std   0.140000  0.000000     0.122222    0.000000  0.132381 0.000000                      0                 0              0
