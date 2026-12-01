# Strict multi-gate feature shortlist

Pool: **389** (existing 299 + novel 90). Gates on **explore only**; confirm is eval-only.  
Tier used: **STRICT** (5 pass all hard gates).

## Gates

| Gate | Rule |
| --- | --- |
| G1 coverage | finite ≥80%, non-constant |
| G2 effect | explore \|d\| ≥ **0.55** |
| G3 not chance | label-permutation → BH-FDR **q≤0.10 within physics-ok family** (149 hypotheses; label-blind prefilter). Raw p≤0.01 for STRONG tier. |
| G4 stability | bootstrap selection freq ≥ **0.35** (80×, corr-prune top-10) |
| G5 physics | tip-over / grasp-place mechanism allowlist |
| G6 nonredundant | greedy \|r\|<0.70; vs locked \|r\|<0.80; ≤2 per mechanism; drop mean/rms clones |

Full-pool FDR across 389 is diagnostic only → **0 pass** at this N (expected).

## Funnel

| Stage | n |
| --- | ---: |
| Pool | 389 |
| Physics-ok | 149 |
| Effect \|d\|≥0.55 | 125 |
| FDR q≤0.10 (physics family) | 9 |
| Full-pool FDR q≤0.10 | 0 |
| STRICT (effect+FDR+stab+physics) | **5** |
| After G6 shortlist | **5** |

## SHORTLIST (STRICT)

| Feature | Source | Mechanism | \|d\|exp | perm p | FDR q | stab | univ LOO | locked? |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `approach_track_err_std` | existing | approach_stability | 1.15 | 0.0035 | 0.083 | 0.975 | 0.69 | yes |
| `novel_finger_sync_at_grasplift_mean` | novel | grasp_closure | 1.33 | 0.0020 | 0.074 | 0.838 | 0.77 | no |
| `novel_lift_closure_slope` | novel | lift_grip_slip | 1.07 | 0.0030 | 0.083 | 0.800 | 0.71 | no |
| `novel_post_release_omega_max` | novel | retreat_yank | 1.24 | 0.0005 | 0.074 | 0.762 | 0.71 | no |
| `carry_right_vy_mean` | existing | transport_lateral | 1.49 | 0.0010 | 0.074 | 0.712 | 0.75 | yes |

### Physical reading

1. Approach palm wobble → knock/contact risk  
2. Finger asynchrony at grasp/lift → insecure grip  
3. Closure drift during lift → slip  
4. Residual angular rate after release → yank/tip impulse  
5. Lateral carry velocity → place momentum / tip torque  

## Near-misses (not selected)

Stable + effect but **fail FDR q≤0.10** (treat as not yet “beyond chance” under this family):

| Feature | \|d\| | p | q | stab |
| --- | ---: | ---: | ---: | ---: |
| `novel_palm_roll_place_std` | 0.94 | 0.013 | 0.107 | 0.55 |
| `carry_right_vz_mean` | 0.85 | 0.014 | 0.107 | 0.53 |
| `novel_finger_sync_std` | 0.78 | 0.036 | 0.158 | 0.46 |

Locked features that **do not** re-pass STRICT (soft-leakage frozen set; keep locked anyway):  
`approach_speed_maxabs` (q=0.15, stab=0.33), `lift_closure_std` (q=0.15, stab=0.30), `prop_retreat_burst_speed` (q=0.11, stab=0.14).

## Eval (no confirm re-ranking)

| Set | confirm | LOO | rep mean |
| --- | ---: | ---: | ---: |
| locked5 frozen | 0.765 | 0.896 | 0.882 |
| strict shortlist (5) | 0.706 | 0.875 | 0.899 |
| **locked5 + 3 strict novel adds** | **0.941** | 0.875 | **0.906** |

## Recommendation

1. **Do not unfreeze locked5** as the primary protocol.  
2. Pre-register **strict novel add-on (3)**:  
   - `novel_finger_sync_at_grasplift_mean`  
   - `novel_lift_closure_slope`  
   - `novel_post_release_omega_max`  
3. Optional watchlist for external data only: `novel_palm_roll_place_std` (barely misses FDR).  
4. Reject keeping `novel_finger_sync_mean` with rms/at_grasplift (redundancy).

Artifacts: `STRICT_SHORTLIST.json`, `strict_gate_diagnostics.csv`, `strict_shortlist_evals.csv`, `strict_shortlist.png`.
