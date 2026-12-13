# Decision tree on 2nd windows

Explore/confirm is the existing 65/35 split. Majority on all 43 is 0.605.
Tree: max_depth 1–3, min_samples_leaf 5, class_weight balanced.
Every confirm episode is labeled. There is no abstain.

| set | depth | leaves | confirm acc | confirm F1 |
| --- | ---: | ---: | ---: | ---: |
| fall_motion | 2 | 3 | 0.750 | 0.667 |
| fall_speed_vz | 2 | 3 | 0.750 | 0.667 |
| fall_motion | 1 | 2 | 0.688 | 0.706 |
| fall_speed_vz | 1 | 2 | 0.688 | 0.706 |
| fall_motion | 3 | 4 | 0.688 | 0.286 |
| fall_speed_vz | 3 | 4 | 0.688 | 0.286 |
| pre_motion | 1 | 2 | 0.625 | 0.400 |
| fall_and_pre | 1 | 2 | 0.625 | 0.400 |
| release_pose | 3 | 4 | 0.500 | 0.500 |
| angles | 1 | 2 | 0.500 | 0.333 |
| pre_motion | 2 | 4 | 0.438 | 0.400 |
| pre_motion | 3 | 4 | 0.438 | 0.400 |
| release_pose | 2 | 3 | 0.375 | 0.167 |
| angles | 2 | 4 | 0.312 | 0.353 |
| angles | 3 | 5 | 0.312 | 0.353 |
| fall_and_pre | 2 | 4 | 0.312 | 0.353 |
| fall_and_pre | 3 | 5 | 0.312 | 0.353 |
| release_pose | 1 | 2 | 0.250 | 0.400 |

## fall_motion depth 2, fit on explore

```
|--- novel_fall_vz_min <= -0.0246
|   |--- class: 0
|--- novel_fall_vz_min >  -0.0246
|   |--- novel_fall_vz_min <= -0.0147
|   |   |--- class: 1
|   |--- novel_fall_vz_min >  -0.0147
|   |   |--- class: 0
```

## fall_motion depth 2, fit on all 43 (descriptive)

```
|--- novel_fall_vz_min <= -0.0234
|   |--- novel_fall_omega_max <= 0.2111
|   |   |--- class: 0
|   |--- novel_fall_omega_max >  0.2111
|   |   |--- class: 0
|--- novel_fall_vz_min >  -0.0234
|   |--- novel_fall_speed_max <= 0.0151
|   |   |--- class: 0
|   |--- novel_fall_speed_max >  0.0151
|   |   |--- class: 1
```
in-sample acc 0.814

## pre_motion depth 2, fit on all 43 (descriptive)

```
|--- novel_pre_omega_max <= 0.1728
|   |--- novel_pre_vz_min <= -0.0165
|   |   |--- class: 1
|   |--- novel_pre_vz_min >  -0.0165
|   |   |--- class: 1
|--- novel_pre_omega_max >  0.1728
|   |--- novel_pre_speed_max <= 0.0260
|   |   |--- class: 1
|   |--- novel_pre_speed_max >  0.0260
|   |   |--- class: 0
```
in-sample acc 0.744

## fall_speed_vz depth 2, fit on explore

```
|--- novel_fall_vz_min <= -0.0246
|   |--- class: 0
|--- novel_fall_vz_min >  -0.0246
|   |--- novel_fall_vz_min <= -0.0147
|   |   |--- class: 1
|   |--- novel_fall_vz_min >  -0.0147
|   |   |--- class: 0
```

## fall_speed_vz depth 2, fit on all 43 (descriptive)

```
|--- novel_fall_vz_min <= -0.0234
|   |--- novel_fall_vz_min <= -0.0247
|   |   |--- class: 0
|   |--- novel_fall_vz_min >  -0.0247
|   |   |--- class: 0
|--- novel_fall_vz_min >  -0.0234
|   |--- novel_fall_speed_max <= 0.0151
|   |   |--- class: 0
|   |--- novel_fall_speed_max >  0.0151
|   |   |--- class: 1
```
in-sample acc 0.814

## release_pose depth 2, fit on all 43 (descriptive)

```
|--- cube_upright_angle_release <= 1.4494
|   |--- cube_roll_release <= 0.7506
|   |   |--- class: 0
|   |--- cube_roll_release >  0.7506
|   |   |--- class: 1
|--- cube_upright_angle_release >  1.4494
|   |--- cube_roll_release <= 1.0083
|   |   |--- class: 0
|   |--- cube_roll_release >  1.0083
|   |   |--- class: 0
```
in-sample acc 0.744

## angles depth 2, fit on all 43 (descriptive)

```
|--- cube_upright_angle_release <= 1.4494
|   |--- novel_fall_pitch_delta <= -0.0759
|   |   |--- class: 0
|   |--- novel_fall_pitch_delta >  -0.0759
|   |   |--- class: 1
|--- cube_upright_angle_release >  1.4494
|   |--- cube_upright_angle_release <= 1.5029
|   |   |--- class: 0
|   |--- cube_upright_angle_release >  1.5029
|   |   |--- class: 0
```
in-sample acc 0.721

## fall_and_pre depth 2, fit on explore

```
|--- novel_pre_omega_max <= 0.1694
|   |--- novel_pre_omega_max <= 0.1425
|   |   |--- class: 1
|   |--- novel_pre_omega_max >  0.1425
|   |   |--- class: 1
|--- novel_pre_omega_max >  0.1694
|   |--- novel_fall_omega_max <= 0.2976
|   |   |--- class: 0
|   |--- novel_fall_omega_max >  0.2976
|   |   |--- class: 1
```

## fall_and_pre depth 2, fit on all 43 (descriptive)

```
|--- novel_fall_vz_min <= -0.0234
|   |--- novel_pre_omega_max <= 0.2379
|   |   |--- class: 0
|   |--- novel_pre_omega_max >  0.2379
|   |   |--- class: 0
|--- novel_fall_vz_min >  -0.0234
|   |--- novel_fall_speed_max <= 0.0151
|   |   |--- class: 0
|   |--- novel_fall_speed_max >  0.0151
|   |   |--- class: 1
```
in-sample acc 0.814
