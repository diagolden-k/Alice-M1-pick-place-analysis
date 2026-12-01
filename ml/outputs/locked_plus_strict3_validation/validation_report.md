# Validation: locked5 + strict novel-3

Frozen combo from `LOCKED_PLUS_STRICT3.json`. Same explore/confirm split as leakage-safe protocol. **No feature reselection.**

## Feature set (8)

**Base locked5:** `approach_track_err_std`, `approach_speed_maxabs`, `lift_closure_std`, `carry_right_vy_mean`, `prop_retreat_burst_speed`

**Strict add-on (3):** `novel_finger_sync_at_grasplift_mean`, `novel_lift_closure_slope`, `novel_post_release_omega_max`

## Primary results

| Metric | locked5 | +strict3 | Δ |
| --- | ---: | ---: | ---: |
| Confirm Acc | 0.824 | 0.941 | +0.118 |
| Confirm F1 | 0.824 | 0.947 | +0.124 |
| Confirm Wilson 95% | [0.590,0.938] | [0.730,0.990] | |
| Confirm boot Acc 95% | [0.588,1.000] | [0.824,1.000] | |
| LOO Acc | 0.896 | 0.896 | +0.000 |
| Repeated Acc mean | 0.867 | 0.895 | +0.028 |
| Repeated Acc q05–q95 | 0.706–1.000 | 0.765–1.000 | |
| CV5 Acc | 0.875 | 0.896 | +0.021 |
| Permutation p (CV5) | 0.0005 | 0.0005 | |
| Explore inner CV | 0.876 | 0.843 | |
| Tuned C | 1.0 | 0.1 | |

## Paired tests (plus vs locked5)

- Confirm McNemar mid-p: b(locked✓ plus✗)=0, c(locked✗ plus✓)=2, p_mid=0.2500
- LOO McNemar mid-p: b=1, c=1, p_mid=1.0000
- Repeated ΔAcc mean=+0.028 (std 0.069); P(plus>locked)=0.50; Wilcoxon greater p=0.0017

- Confirm episodes fixed by plus: **2** (episodes **33**, **34** — prior locked false negatives), broken: **0**

## Coefficients (plus model, explore-fit)

```
                            feature  coef_std  abs_coef
                carry_right_vy_mean -0.352101  0.352101
             approach_track_err_std -0.324730  0.324730
novel_finger_sync_at_grasplift_mean  0.290924  0.290924
       novel_post_release_omega_max  0.246745  0.246745
              approach_speed_maxabs -0.242821  0.242821
           novel_lift_closure_slope  0.235430  0.235430
                   lift_closure_std  0.214338  0.214338
           prop_retreat_burst_speed  0.126378  0.126378
```

## Verdict

**addon_helps_on_confirm_and_repeated**

- Locked5 remains the frozen primary protocol identity.
- This 8-feature combo is validated as a **candidate add-on**; for generalization claims, confirm on external episodes without reselection.

Artifacts under `ml/outputs/locked_plus_strict3_validation/`.
