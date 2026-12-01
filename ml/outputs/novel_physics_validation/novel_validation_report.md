# Novel physics feature validation

## Verdict

Feasible CSV/FK novel features **do add usable signal**, but only as a **small curated add-on**. Dumping all non-redundant candidates overfits.

| Metric | Value |
| --- | --- |
| Novel features built | 90 |
| Informative (\|d\|≥0.4 or univ LOO≥0.65) | 58 |
| Keep strict (informative + \|r\|<0.85 vs existing & locked) | 41 |
| Locked5 confirm / repeated-holdout Acc | 0.765 / 0.882 |
| Locked5 + top5 strict | **0.941** / 0.876 |
| Locked5 + all keep_strict | 0.824 / **0.775** (rep drop) |

## What works

1. **Finger sync** (`novel_finger_sync_*`): strongest unique signal; best single add-on `|d|=1.26`, univ LOO 0.77; max \|r\| vs locked ≈0.52.
2. **Post-release ω/speed max**: place/release residual motion; moderately corr with retreat-burst props but still below 0.85 vs bank; good small add-on.
3. **Lift closure slope/drop**: slip proxy complementary to locked `lift_closure_std` (r≈0.62).
4. **Palm roll at place** (std/maxabs): tip-over lean stats; not identical to `prop_tilt_pitch_release` (r≈0.79–0.85).

## What fails / is redundant

| Family | Finding |
| --- | --- |
| **Regrasp event counters** | Fixed: ep2 now flags `novel_has_regrasp=1` with 6 approach closure peaks / 2 upcrossings. But label effect is weak (`|d|≈0.3`); not keep-strict. |
| **Approach closure mean/std** | Informative but **r=1.0** with existing bank → exact duplicate; discarded. |
| **Post-release means** | Highly redundant with `prop_retreat_burst_*` (r>0.94); use **max** variants instead. |
| **Thumb-gap means / tip@release** | Collapse onto lift_closure / prop_tilt (r>0.95). |
| **All-41 keep dump** | Confirm ↑ but repeated-holdout ↓ ~10pp → do not promote. |

## Add-on results (locked5 frozen)

| Set | n_feat | confirm | rep mean | Δconfirm | Δrep |
| --- | ---: | ---: | ---: | ---: | ---: |
| locked5 | 5 | 0.765 | 0.882 | — | — |
| + top3 strict | 8 | 0.882 | 0.876 | +0.118 | −0.006 |
| + top5 strict | 10 | **0.941** | 0.876 | **+0.176** | −0.006 |
| + finger (4) | 9 | 0.941 | 0.862 | +0.176 | −0.021 |
| + lift_slip (2) | 7 | 0.882 | 0.869 | +0.118 | −0.013 |
| + post_release (3) | 8 | 0.882 | 0.878 | +0.118 | −0.004 |
| + best one | 6 | 0.882 | 0.879 | +0.118 | −0.003 |
| + all keep_strict | 46 | 0.824 | 0.775 | +0.059 | −0.107 |

## Recommended a-priori add-on (≤5, deduped)

Do **not** re-freeze locked5. For a future external-episode confirm, pre-register:

1. `novel_finger_sync_at_grasplift_mean`
2. `novel_post_release_omega_max`
3. `novel_lift_closure_slope`
4. `novel_palm_roll_place_std`
5. `novel_finger_sync_rms`

Drop `novel_finger_sync_mean` — it overlaps rms (|r|≈0.93) and at_grasplift (|r|≈0.88). Combined-bank check: `ml/outputs/combined_feature_bank_validation/`.

## Episode 2 sanity

Video failed-first-grasp is now encoded as approach closure oscillations (`novel_n_approach_closure_peaks=6`, `novel_has_regrasp=1`, approach max/secure≈0.44). That is diagnostically useful for case review, but those counters are **not** strong global success/fail predictors on N=48.

## Reproduce

```bash
python ml/build_novel_physics_features.py
python ml/validate_novel_physics_features.py
```

Artifacts: `ml/outputs/novel_physics_features/`, `ml/outputs/novel_physics_validation/`.
