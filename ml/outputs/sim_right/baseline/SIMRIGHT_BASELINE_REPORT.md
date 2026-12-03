# Sim-right (2nd dataset) baseline

Simulation / **right-hand** pick-and-place. Motion:
approach(→right) → descend → grasp → lift → carry_left → place (release only; no retreat).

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
approach_speed_maxabs
descend_joint_speed_rms
```

- Confirm Acc: **0.562** [0.312, 0.812]
- Confirm F1: 0.222
- LOO Acc: 0.558
- Permutation p: 0.3633
- Lift vs majority: -0.042

### Comparison — raw top-5

```
descend_joint_speed_mean
lift_speed_maxabs
novel_approach_frac_midclose
approach_speed_maxabs
descend_joint_speed_rms
```

- Confirm Acc: **0.562** [0.312, 0.812]
- Confirm F1: 0.222
- LOO Acc: 0.558
- Permutation p: 0.3633
- Lift vs majority: -0.042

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
