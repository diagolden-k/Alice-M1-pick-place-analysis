# In-distribution augmentation (leakage-safe locked features)

Synthetics are train-only and OOD-filtered; confirm/test = originals only.

## Methods

- `none`: originals only
- `mixup_light` / `mixup`: same-label convex combinations
- `local_gauss_mild` / `local_gauss`: class-PCA local noise + OOD gate
- `traj_light` / `traj_light_soft`: trajectory-cache synth (parent∈train); soft uses min/max±margin
- `mixup_plus_traj_light_soft`: mixup + soft-gated traj light

Note: strict/soft traj gates kept **0** synthetics on the locked k=5 hull
(`approach_speed_maxabs` / `prop_retreat_burst_speed` leave the explore range).
Feature-space mild Gaussian stays inside and is preferred.

## Primary confirm (fixed split)

                    method  n_synth_kept  keep_rate  confirm_acc  confirm_f1  train_logloss
                      none             0   1.000000     0.764706    0.750000       0.213951
               mixup_light            28   0.903226     0.705882    0.705882       0.125659
                     mixup            82   0.881720     0.764706    0.777778       0.087639
          local_gauss_mild            22   0.709677     0.882353    0.888889       0.173649
               local_gauss            63   0.677419     0.882353    0.888889       0.125340
                traj_light             0   0.000000     0.764706    0.750000       0.213951
           traj_light_soft             0   0.000000     0.764706    0.750000       0.213951
mixup_plus_traj_light_soft            31   0.333333     0.647059    0.625000       0.144904

## Expanded repeated validation (80 splits)

                    method  repeat_acc_mean  repeat_acc_std  repeat_acc_q05  repeat_logloss_mean  delta_acc_vs_none_repeat  delta_logloss_vs_none_repeat  repeat_keep_rate_mean
          local_gauss_mild         0.875735        0.078861        0.705882             0.312659                  0.004412                     -0.082860               0.686290
                      none         0.871324        0.082179        0.705882             0.395519                  0.000000                      0.000000               1.000000
                traj_light         0.871324        0.082179        0.705882             0.395519                  0.000000                      0.000000               0.000000
           traj_light_soft         0.871324        0.082179        0.705882             0.395519                  0.000000                      0.000000               0.000000
               mixup_light         0.866912        0.079827        0.705882             0.268950                 -0.004412                     -0.126569               0.885887
mixup_plus_traj_light_soft         0.857353        0.084118        0.705882             0.260022                 -0.013971                     -0.135498               0.333333
                     mixup         0.855882        0.084702        0.705882             0.184754                 -0.015441                     -0.210766               0.884140
               local_gauss         0.854412        0.074274        0.761765             0.214327                 -0.016912                     -0.181193               0.652285

## Recommendation: `local_gauss_mild`

- Prefer methods that lower train log-loss (smoother fit) without dropping confirm Acc.
- Heavy/unfiltered traj aug is avoided; OOD keep-rate is reported.

## Verdict

```
indist_aug_for_smoothing_with_original_only_eval
```
