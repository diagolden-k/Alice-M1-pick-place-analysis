# Sim fall-window protocol (2nd only)

Failure for this dataset is rotation or tilt after release, including the drop.
The score uses three hand signals from the 0.5 s after the fingers open:

- `novel_fall_omega_max`
- `novel_fall_speed_max`
- `novel_fall_vz_min` (more downward = more violent)

Ranks are computed against the **explore** distribution. Labels do not set the cuts.

- **Fail** if any violent rank ≥ 0.75
- **Abstain** otherwise. The score is still written so episodes can be ranked.
  A calm hand is not called success: that tail is only weakly enriched for success.

1st features (approach tracking, retreat, absolute finger closure) are not in this rule.

## Result

- explore: decided 14/27 (coverage 0.52), accuracy 0.714, abstain 13
- confirm: decided 8/16 (coverage 0.50), accuracy 0.875, abstain 8
- all: decided 22/43 (coverage 0.51), accuracy 0.773, abstain 21

Majority class on all 43 episodes: 0.605.
Confirm accuracy is only over episodes the rule is willing to call.
Cube top-5 on this same confirm split was 0.625 with no abstentions.

## Artifacts

- `episode_calls.csv`
- `summary.json`
