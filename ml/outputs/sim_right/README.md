# Sim-right (2nd dataset) feature bank

Alice M1 **simulation** pick-and-place with the **right** hand.

## How it differs from 1st / Strict5

| | 1st (Strict5) | 2nd (this folder) |
| --- | --- | --- |
| Source | Real robot logs | Simulation |
| Active hand | Left | Right |
| Motion | approach → grasp → lift → **carry_right** → place → retreat | approach(→right) → **descend** → grasp → lift → **carry_left** → place (no retreat) |
| FPS | ~30 | ~9.31 |
| N | 48 (27/21) | 43 (17/26) |
| CSV schema | `state.*` / `action.*`, `l_hand_*` | `observation.state.*` / `action.*`, `right_index` / `right_thumb(_aux)` |

**Do not reuse Strict5 features** (`carry_right_vy_mean`, …) on this bank without re-selection.

## Rebuild

```bash
python3 ml/build_sim_right_feature_bank.py
python3 ml/run_sim_right_baseline.py
```

## Artifacts

- `dataset_profile.json` — counts, fps, phase list
- `episode_phase_features.csv` / `novel_physics_features.csv` / `combined_feature_bank.csv`
- `baseline/` — explore-only top-5 freeze + confirm Acc / LOO / permutation
