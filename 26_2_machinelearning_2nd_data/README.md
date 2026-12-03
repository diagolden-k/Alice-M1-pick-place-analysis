# 2nd dataset — simulation, right hand

- **Source**: simulation (not real robot logs)
- **Active hand**: right
- **Labels**: `data/success` (17) / `data/fail` (26) → N=43
- **Rate**: ≈9.31 fps (`timestamp` median Δt ≈ 0.107 s)
- **Schema**: `observation.state.*` + `action.*` with `right_index` / `right_thumb` / `right_thumb_aux` naming

## Motion sequence

1. Move right (−Y)
2. Descend (−Z)
3. Grasp
4. Lift (+Z)
5. Move left (+Y)
6. Place / release only (no retreat phase)

Normalized loading + phase segmentation live in `viz/dataset_io.py` and `viz/phases.py` (`estimate_phases_right`).
Feature bank / baseline: `ml/outputs/sim_right/`.
