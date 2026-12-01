# Feature physics review + confirm misclassification video audit

Date: 2026-12-01 (Asia/Seoul)  
Locked set: `leakage_safe_v1` (k=5)  
Misclassified confirm episodes (label=success, pred=fail): **2, 33, 34**

## 1. Do locked features make physical sense?

| Feature | Physical meaning | Tip-over relevance | Verdict |
| --- | --- | --- | --- |
| `approach_track_err_std` | Palm tracking wobble while approaching | Contact/knock risk before grasp | **Yes** |
| `approach_speed_maxabs` | Peak approach speed | Collision / impact tip risk | **Yes** |
| `lift_closure_std` | Hand-closure variability during lift | Grip instability while raising | **Yes (proxy)** |
| `carry_right_vy_mean` | Mean lateral palm velocity in carry | Momentum into place; residual tip torque | **Yes** |
| `prop_retreat_burst_speed` | Speed right after fingers open | Snag/yank after release | **Yes** |

Overall: the locked five are **mechanism-plausible** for tip-over, not arbitrary stats.  
Gap: they emphasize **approach / transport / retreat**, and under-represent **place/release geometry** (the moment tip-over actually happens).

## 2. What is missing / worth adding?

Prefer candidates with tip-over physics **and** moderate correlation to the locked set (|r|≲0.5), so they add information rather than clones.

| Candidate | Why physically | \|Cohen's d\| | max \|r\| vs locked | Priority |
| --- | --- | ---: | ---: | --- |
| `prop_tilt_pitch_release` | Wrist/arm pose at open → bottle lean at release | 0.78 | 0.41 | **High** |
| `cand_open_duration` / `prop_open_dur_ratio` | How fast the hand opens at place | 0.65–0.68 | 0.14–0.21 | **High** |
| `prop_grasp_tight_std` | Grip fluctuation while holding | 0.67 | 0.44 | Medium |
| `prop_z_release` | Release height above tray | 0.54 | 0.42 | Medium |
| `carry_right_vz_mean` | Vertical motion during carry/place setup | 0.85 | 0.54 | Medium (somewhat collinear) |
| `lift_duration` | Slow lift / hesitation | 0.86 | 0.61 | Low–med (more collinear) |
| `approach_joint_speed_std` | Approach joint jerkiness | 1.00 | **0.86** | **Skip** (near-duplicate of locked approach terms) |
| `prop_vz_descent` | Softness of final descent | 0.09 | 0.20 | Weak on this dataset |

Recommended next freeze experiment (do **not** refit on full 48 for selection):  
evaluate a **pre-specified +2** add-on `{prop_tilt_pitch_release, cand_open_duration}` only on a future external holdout / nested protocol.

## 3. Video audit of confirm false negatives

Videos: `26_2_machinelearning_1st_video/observation.images.left_view/episode_00000{2,33,34}.mp4`

All three are **true successes** (bottle remains upright). Classifier false-negatives come from **fail-like kinematics that still recovered**.

### Episode 2 (P_success≈0.13)
- Video: fast swoop approach, clean vertical lift/place, **slow cautious retreat**; no tip-over.
- Drivers: `approach_speed_maxabs` z=+2.38 vs success; weak retreat burst z=−1.18; very flat `lift_closure_std` z=−1.49.
- Mode: **aggressive approach profile** without actual collision.

### Episode 33 (P_success≈0.48)
- Video: normal approach; after release ~08.75s bottle **wobbles** then stands upright (~09.5s+). SUCCESS label OK.
- Drivers: `carry_right_vy_mean` z=+1.39 (atypical lateral transport signature).
- Mode: **high lateral carry → release wobble**, recovered balance.

### Episode 34 (P_success≈0.15)
- Video: slightly jerky/fast approach; tilted release with visible wobble; stays upright.
- Drivers: approach track/speed elevated; `carry_right_vy_mean` z=+1.65.
- Mode: **unstable place kinematics** that do not tip.

## 4. Implications

1. Locked features are physically coherent but **place/release tilt & open timing are the biggest missing mechanisms**.
2. Errors are mostly **false negatives on recovering placements**, not random noise.
3. Video review is feasible and useful; for ep33 an initial tip-over read was corrected on frame re-check — use end-state uprightness as ground truth.
4. Do not expand the locked list by fishing on these 48 labels; propose `{tilt_release, open_duration}` a priori and validate on new episodes.

## Artifacts / commands

```bash
# misclassified confirm rows
python3 - <<'PY'
import pandas as pd
p=pd.read_csv('ml/outputs/leakage_safe_protocol/confirm_predictions.csv')
print(p[p.label!=p.pred])
PY
```
