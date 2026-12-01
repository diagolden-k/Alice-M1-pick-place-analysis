# Plus3 settings-sensitivity validation

Frozen features (`LOCKED_PLUS_STRICT3.json`). No feature reselection / no new episodes.
Default protocol-tuned plus3 confirm: **0.941** (C=0.1).
Verdict: **plus3_stable_across_settings** (with important C / preprocess caveats)

## Recommended settings lock (keep)

| Knob | Keep | Why |
| --- | --- | --- |
| Features | locked5+strict3 frozen | no reselection |
| Model | LogReg **l2** | l1/elasticnet hurt confirm |
| `class_weight` | **balanced** | best confirm/LOO/rep |
| Scaler | **standard or robust** | no-scaler collapses to ~0.71 |
| Imputer | median/mean | equivalent here |
| `C` | **tune on train** (lands ~0.05–0.1) | fixed C≥1 overfits/underperforms |
| Threshold | **0.5** (default) | explore-selected thr did not beat 0.5 on confirm |
| Solver | lbfgs/liblinear/saga (l2) | interchangeable |

## Critical sensitivities

- **`C` is the main knob:** plus3 confirm is 0.941 at C∈{0.03,0.1,0.3} but drops to 0.824 at C=1 and ≤0.706 at C≥3. Always tune C; do not freeze a large C.
- **No scaling is harmful** (confirm 0.706). MinMax is milder degradation (0.882).
- **l1 penalty** weakens the add-on (confirm 0.71–0.76).
- Random-split means are similar locked vs plus (Δ≈0); gains concentrate on the frozen explore/confirm protocol and many matched settings where plus ≥ locked (~86%).

## Head-to-head (plus − locked) by settings axis

```
                  axis  n_pairs  locked_mean  plus_mean  delta_mean  delta_std  frac_plus_ge  frac_plus_better  plus_acc_min  plus_acc_max
             optimizer        3        0.824      0.941       0.118      0.000         1.000             1.000         0.941         0.941
        penalty_solver        6        0.755      0.853       0.098      0.081         1.000             0.667         0.706         0.941
                C_tune       12        0.833      0.926       0.093      0.061         1.000             0.917         0.882         0.941
            preprocess        8        0.779      0.868       0.088      0.066         1.000             0.750         0.706         0.941
          class_weight        5        0.776      0.859       0.082      0.080         1.000             0.600         0.765         0.941
threshold_confirm_diag        5        0.776      0.812       0.035      0.071         1.000             0.200         0.706         0.941
                     C        8        0.801      0.824       0.022      0.041         0.875             0.500         0.647         0.941
        split_protocol       75        0.897      0.897       0.000      0.060         0.787             0.173         0.700         1.000
```

Overall weighted P(plus≥locked) ≈ **0.86**, mean Δ ≈ **+0.067**

## Plus3 stability by axis

```
                      axis  n  acc_mean  acc_std  acc_min  acc_max                  best_setting             worst_setting
                 optimizer  3     0.941    0.000    0.941    0.941                  max_iter=200              max_iter=200
                    C_tune 12     0.926    0.025    0.882    0.941            grid_coarse_inner3          grid_wide_inner3
            split_protocol 75     0.897    0.075    0.700    1.000                        ts=0.5                    ts=0.8
                preprocess  8     0.868    0.096    0.706    0.941 scaler=standard|impute=median scaler=none|impute=median
              class_weight  5     0.859    0.060    0.765    0.941                      balanced             w0=2.0_w1=1.0
            penalty_solver  6     0.853    0.095    0.706    0.941                      l2/lbfgs                   l1/saga
                         C  8     0.824    0.114    0.647    0.941                        C=0.03                    C=30.0
threshold_explore_selected  1     0.824    0.000    0.824    0.824                     thr=0.400                 thr=0.400
    threshold_confirm_diag  5     0.812    0.078    0.706    0.941                       thr=0.5                   thr=0.7
```

## Notable plus3 best/worst settings

- **C**: best `C=0.03` acc=0.941; worst `C=30.0` acc=0.647
- **C_tune**: best `grid_coarse_inner3` acc=0.941; worst `grid_wide_inner3` acc=0.882
- **class_weight**: best `balanced` acc=0.941; worst `w0=2.0_w1=1.0` acc=0.765
- **optimizer**: best `max_iter=200` acc=0.941; worst `max_iter=200` acc=0.941
- **penalty_solver**: best `l2/lbfgs` acc=0.941; worst `l1/saga` acc=0.706
- **preprocess**: best `scaler=standard|impute=median` acc=0.941; worst `scaler=none|impute=median` acc=0.706
- **split_protocol**: best `ts=0.5` acc=1.000; worst `ts=0.8` acc=0.700
- **threshold_confirm_diag**: best `thr=0.5` acc=0.941; worst `thr=0.7` acc=0.706
- **threshold_explore_selected**: best `thr=0.400` acc=0.824; worst `thr=0.400` acc=0.824

## Axes swept

1. LogReg `C` grid
2. C-tuning grids × inner CV folds
3. `class_weight` variants
4. penalty/solver (`l2/l1/elasticnet`)
5. scaler/imputer combos
6. decision threshold (explore-selected + confirm diagnostic sweep)
7. split train_size × seeds
8. optimizer `max_iter`

Artifacts: `settings_sweep_raw.csv`, `settings_head_to_head.csv`, `settings_sweep_overview.png`
