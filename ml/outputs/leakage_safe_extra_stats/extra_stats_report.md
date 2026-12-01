# Leakage-safe extra statistical validation

Locked features only (no reselection). Uses the same explore/confirm split.

## 1. Confirm vs chance / majority

- Confirm Acc = **0.824** (14/17)
- Wilson 95% CI = **[0.590, 0.938]**
- Exact binomial H1: Acc > majority(0.562) → p = **0.02353**
- McNemar vs majority (exact) → p = **0.3438** (model-only correct=7, majority-only=3)

## 2. Confirm class metrics

- Precision=1.000, Recall=0.700, Specificity=1.000, F1=0.824, AUC=0.943
- Confusion: TP=7, TN=7, FP=0, FN=3

## 3. Prespecified univariate tests (k=5)

- FDR≤0.05: **5 / 5**
- FDR≤0.10: **5 / 5**

                 feature  cohens_d  cliffs_delta  welch_p  welch_p_fdr  mannwhitney_p
  approach_track_err_std -1.284734      0.626102 0.000204     0.001021       0.000235
   approach_speed_maxabs -0.824110      0.477954 0.015340     0.015340       0.005021
        lift_closure_std  0.771866     -0.414462 0.007274     0.009093       0.015034
     carry_right_vy_mean -1.037298      0.541446 0.000596     0.001490       0.001474
prop_retreat_burst_speed  0.901698     -0.527337 0.001844     0.003073       0.001957

## 4. LOO probability quality

- LOO Acc=0.896, Brier=0.110
- Calibration slope=1.053 (ideal 1), intercept=0.174 (ideal 0)

## 5. Optimism-corrected accuracy (.632)

- Apparent=0.917, OOB mean=0.840, **.632=0.868**, .632+=0.865

## 6. Repeated confirm-like splits (n=100, features fixed)

- Acc mean±std = **0.872 ± 0.080**
- Acc q05/q50/q95 = 0.706 / 0.882 / 1.000
- Fraction > majority = **1.00**
- Wilcoxon(Acc − majority > 0) p = **1.179e-18**

## 7. Dissimilar group LOO

- KMeans(k=4) leave-one-group Acc = **0.708**

## 8. External N planning (approx)

- To claim Acc=0.70 vs majority: ~**98** episodes
- To claim Acc=0.80 vs majority: ~**31** episodes
- To claim current confirm Acc=0.82: ~**25** episodes

## Verdict

```
extra_stats_support_signal_with_wide_uncertainty
```

Signal remains after locked-feature inferential tests, but interval estimates stay wide at N=48; external episodes are still required for a tight deploy claim.
