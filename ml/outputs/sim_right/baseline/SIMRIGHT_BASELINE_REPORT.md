# Sim-right (2nd dataset) baseline

Simulation / **right-hand** pick-and-place. Motion:
approach(→right) → descend → grasp → lift → carry_left → place → retreat.

## Protocol

- Explore/confirm stratified split (65%/35%), seed=42
- Rank features on **explore only** by |Cohen's d|
- Freeze top-5 (raw + physics-filtered), tune LogReg `C` on explore LOO
- Score **confirm once**; secondary LOO + permutation on frozen set
- Primary locked list = physics-filtered (drops `*_frac` / `*_duration`)

## Results

N=43 (success 17 / fail 26), majority=0.605

### Primary — physics top-5

```
descend_joint_speed_mean
lift_speed_maxabs
novel_approach_frac_midclose
novel_omega_carryplace_mean
place_track_err_mean
```

- Confirm Acc: **0.688** [0.438, 0.875]
- Confirm F1: 0.444
- LOO Acc: 0.605
- Permutation p: 0.1858
- Lift vs majority: +0.083

### Comparison — raw top-5

```
place_frac
descend_joint_speed_mean
lift_speed_maxabs
retreat_frac
novel_approach_frac_midclose
```

- Confirm Acc: **0.500** [0.250, 0.750]
- Confirm F1: 0.200
- LOO Acc: 0.581
- Permutation p: 0.2727
- Lift vs majority: -0.105

## Why not Strict5?

Strict5 was selected on **real left-hand** 1st data (`carry_right_vy_mean`, …).
This 2nd bank uses **right-hand** phases (`carry_left`, `descend`) at ~9.3 fps with a
different CSV schema — features must be re-selected (done here from scratch).

## Artifacts

- `LOCKED_SIMRIGHT_FEATURES.json` (primary = physics5)
- `LOCKED_SIMRIGHT_PHYSICS5.json` / `LOCKED_SIMRIGHT_TOP5.json`
- `explore_feature_ranking.csv`
- `explore_confirm_split.csv`
- `predictions.csv`
- `summary.json`
- `explore_top_effects.png`
