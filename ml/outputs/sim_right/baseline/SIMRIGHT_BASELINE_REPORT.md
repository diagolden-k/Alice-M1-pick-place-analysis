# Sim-right (2nd dataset) baseline

Simulation / **right-hand** cube drop. Task label ≈ whether the cube landed on its **bottom face**.
Motion: approach(→right) → descend → grasp → lift → carry_left → place (release).
Post-release hand frames are not a retreat phase; cube_* uses a short release_tail window only.

CSV has **no cube pose** — upright landing is inferred from palm tip/ω + release impact
(rigid-grasp proxy). See `cube_landing_features.csv`.

## Protocol

- Explore/confirm stratified split (65%/35%), seed=42
- Rank features on **explore only** by |Cohen's d|
- Freeze top-5 (cube / physics / raw), tune LogReg `C` on explore LOO
- Primary = cube-landing freeze when available

## Results

N=43 (success 17 / fail 26), majority=0.605

### Primary — cube-landing top-5

```
cube_tip_delta_carry
cube_omega_carry_mean
cube_omega_carry_rms
cube_omega_carry_max
cube_speed_release
```

- Confirm Acc: **0.625** [0.375, 0.875]
- Confirm F1: 0.571
- LOO Acc: 0.651
- Permutation p: 0.0739
- Lift vs majority: +0.020

### Comparison — physics top-5

```
descend_joint_speed_mean
lift_speed_maxabs
cube_tip_delta_carry
novel_approach_frac_midclose
approach_speed_maxabs
```

- Confirm Acc: **0.625** [0.375, 0.875]
- Confirm F1: 0.400
- LOO Acc: 0.558
- Permutation p: 0.3573
- Lift vs majority: +0.020

### Comparison — raw top-5

```
descend_joint_speed_mean
lift_speed_maxabs
cube_tip_delta_carry
novel_approach_frac_midclose
approach_speed_maxabs
```

- Confirm Acc: **0.625** [0.375, 0.875]
- Confirm F1: 0.400
- LOO Acc: 0.558
- Permutation p: 0.3573
- Lift vs majority: +0.020

## Why not Strict5?

Strict5 targets real left-hand tumbler pick-and-place. This bank targets sim cube upright landing.

## Artifacts

- `LOCKED_SIMRIGHT_FEATURES.json` (primary)
- `LOCKED_SIMRIGHT_CUBE5.json` / `LOCKED_SIMRIGHT_PHYSICS5.json` / `LOCKED_SIMRIGHT_TOP5.json`
- `../cube_landing_features.csv`
- `explore_feature_ranking.csv`, `summary.json`, `predictions.csv`
