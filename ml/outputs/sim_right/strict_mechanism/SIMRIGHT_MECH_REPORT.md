# Sim-right mechanism shortlist

Same selection rules as 1st Strict5, on the 2nd sim / right-hand bank.
Explore/confirm split is the existing baseline split (seed 42, 65/35). Confirm was not used to rank features.

## What changed vs cube top-5

Cube top-5 kept three carry-ω summaries (mean, rms, max) of one signal.
This pass keeps **one feature per mechanism**. An event shape replaces the summary
only when its |d| is at least 90% of that summary. mean/rms/max are collapsed
before FDR so they are not counted as separate tests.

New event columns: `novel_descend_speed_at_contact`, `novel_open_duration_s`,
`novel_open_closure_slope`, `novel_carry_closure_drop`.

## Funnel

| stage | n |
| --- | ---: |
| physics allowlist | 73 |
| |d| ≥ 0.55 | 14 |
| FDR q ≤ 0.1 | 0 |
| STRICT (FDR + stab ≥ 0.35) | 0 |
| after clone + |r|<0.7 prune | 0 |
| selected tier | strong_fill |

## Selected

- features: descend_joint_speed_mean, cube_tip_delta_carry, novel_approach_frac_midclose, approach_speed_maxabs
- confirm Acc **0.562** [0.312, 0.812], F1 0.000, LOO 0.512, lift -0.042, perm p 0.4216

Mechanisms: descend_contact, transport_orientation, regrasp, approach_speed

## Comparison — previous cube top-5, same split, same model

- features: cube_tip_delta_carry, cube_omega_carry_mean, cube_omega_carry_rms, cube_omega_carry_max, cube_speed_release
- confirm Acc **0.625** [0.375, 0.875], F1 0.571, LOO 0.651, lift +0.020, perm p 0.2547

## Gate survivors

| feature | mechanism | |d| | p | q | stab | strict |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `descend_joint_speed_mean` | descend_contact | 0.91 | 0.023 | 0.313 | 0.90 | False |
| `cube_tip_delta_carry` | transport_orientation | 0.85 | 0.032 | 0.313 | 0.80 | False |
| `novel_approach_frac_midclose` | regrasp | 0.85 | 0.037 | 0.313 | 0.57 | False |
| `approach_speed_maxabs` | approach_speed | 0.80 | 0.038 | 0.313 | 0.88 | False |

## Sign check on the frozen split

Large explore |d| is not enough. Two of the selected features reverse direction on confirm, so the logistic rule fit on explore does not travel.

| feature | d explore | d confirm | same sign |
| --- | ---: | ---: | --- |
| `descend_joint_speed_mean` | -0.91 | +0.45 | FLIP |
| `cube_tip_delta_carry` | -0.85 | -0.16 | yes |
| `novel_approach_frac_midclose` | +0.85 | -0.88 | FLIP |
| `approach_speed_maxabs` | -0.80 | -0.31 | yes |
| `cube_speed_release` | -0.62 | -0.72 | yes |
| `place_vz_mean` | +0.71 | +0.46 | yes |
| `lift_closure_maxabs` | -0.66 | -0.46 | yes |
| `novel_descend_speed_at_contact` | -0.69 | -0.11 | yes |
| `novel_open_duration_s` | +0.32 | -0.04 | FLIP |
| `novel_lift_closure_slope` | -0.07 | +0.70 | FLIP |
| `novel_carry_closure_drop` | -0.05 | -0.31 | yes |
| `novel_post_release_vz_mean` | +0.47 | +0.59 | yes |

On explore, the 1st event shapes `novel_open_duration_s`, `novel_lift_closure_slope`, and `novel_carry_closure_drop` are near zero (|d| ≤ 0.32), so the effect gate does not keep them. A large confirm |d| on the lift slope is one 16-episode split and the sign does not match explore.

## Repeated holdout (40×, C=0.1, no re-ranking)

| set | what it is |
| --- | --- |
| cube5 | previous freeze (three carry-ω clones + tip delta + release speed) |
| release_only | one place-impact feature, `cube_speed_release` |
| same_sign_mech | mechanisms whose success/fail direction also agreed on the real data: approach speed, lift closure, release vz, plus carry tip delta |

| set | repeated acc mean | std |
| --- | ---: | ---: |
| cube5 | 0.613 | 0.084 |
| release_only | 0.633 | 0.087 |
| same_sign_mech | 0.595 | 0.098 |

`release_only` is within the noise of cube5. Collapsing clones does not raise accuracy on N=43. It does show that the extra ω mean/rms/max terms were not buying a new mechanism.
