# Leakage-safe protocol (N=48)

Goal: keep **statistical validity** without throwing away the usable kinematic signal.

## Non-negotiables

1. **Freeze features before confirm scoring.**  
   Locked list: `LOCKED_FEATURES.json` (`leakage_safe_v1`, k=5).  
   Do **not** re-rank by |Cohen's d|, stability, or LOO on the full 48 after this freeze.
2. **Explore may tune coefficients only** (LogReg `C`). No feature / model-family search on confirm.
3. **Confirm is scored once** for the primary accuracy claim.
4. Report **intervals + baseline lift + permutation p**, not a lone Acc point.
5. Quality score validation uses **explore-fit weights**, scored on **confirm**, with **no in-sample classifier probability blend**.

## Why k=5 LogReg

| Option | Problem / role |
| --- | --- |
| Global top-25 \|d\| | Selection leakage (original ~94%) |
| Unfrozen stable9 | Soft leakage; 9 params is heavy for N=48 |
| Nested full-pool search | Honest but noisy (~0.65–0.75) and unstable Jaccard |
| **Frozen k=5 mechanism shortlist** | Small hypothesis space; matches prior tiny-set recommendation |

Soft leakage remains historically (list informed by past work on these episodes). This protocol **stops further peeking** and makes the next external episodes decisive.

## Workflow

```text
LOCKED_FEATURES.json ──► load X[:, locked]
        │
        ├─ stratified explore (65%) / confirm (35%)
        │
        ├─ explore: inner CV tune C → fit LogReg
        ├─ confirm: score ONCE  → primary Acc / F1 / bootstrap CI
        │
        ├─ secondary: LOO on all with locked feats (uncertainty only)
        ├─ secondary: permutation test (locked feats)
        └─ quality: weights from explore only → corr on confirm
```

## How to cite numbers

- **Primary:** confirm Acc (once) ± bootstrap CI, vs majority.
- **Secondary:** locked LOO / permutation p.
- **Not for generalization claims:** old optimistic 94%, in-sample `episode_results`, quality corr with in-sample `P_success`.

## Commands

```bash
python ml/run_leakage_safe_protocol.py
python ml/run_leakage_safe_extra_stats.py   # binomial/Wilson/FDR/.632/repeats/...
python ml/run_leakage_safe_augmentation.py # in-distribution train-only aug + expanded val
python ml/validate_augmentation_ok.py      # is recommended aug statistically OK?
python ml/build_novel_physics_features.py  # CSV/FK tip-over / regrasp / sync / slip / impact
python ml/validate_novel_physics_features.py
python ml/validate_combined_feature_bank.py  # existing 299 + novel 90 pooled
python ml/select_strict_feature_shortlist.py  # multi-gate shortlist on full pool
python ml/validate_locked_plus_strict3.py     # validate locked5 + strict novel-3
python ml/validate_locked_plus_strict3_robustness.py  # multi-model / data-variant stress
python ml/validate_plus3_no_new_data_suite.py         # exhaustive no-new-data validation menu
python ml/validate_plus3_settings_sweep.py            # plus3 hyperparam/preprocess/split sweeps
python ml/validate_plus3_remaining_stress.py          # small-train, free-select, worst-case
```

Artifacts:
- `ml/outputs/leakage_safe_protocol/`
- `ml/outputs/leakage_safe_extra_stats/`
- `ml/outputs/leakage_safe_augmentation/`
- `ml/outputs/augmentation_ok_validation/`
- `ml/outputs/novel_physics_features/`
- `ml/outputs/novel_physics_validation/`
- `ml/outputs/combined_feature_bank_validation/`
- `ml/outputs/strict_feature_shortlist/`

### Novel physics features (candidates only)

Locked k=5 is unchanged. Novel features may be **pre-registered** as a future ≤5 add-on after external confirmation; do not re-fish on these 48. Deduplicate finger_sync mean/rms (keep at_grasplift ± rms). See `novel_validation_report.md` and `combined_validation_report.md`.

### Strict multi-gate shortlist

`select_strict_feature_shortlist.py` applies effect + physics-family FDR + bootstrap stability + mechanism allowlist + corr prune on the full 389 pool (explore-only gates). Does **not** unfreeze locked5; use `STRICT_SHORTLIST.json` for external confirm / optional add-on.

### Locked5 + strict3 candidate add-on

Frozen identity: `LOCKED_PLUS_STRICT3.json` (locked5 +  
`novel_finger_sync_at_grasplift_mean`, `novel_lift_closure_slope`, `novel_post_release_omega_max`).  
Validate with `validate_locked_plus_strict3.py` (same explore/confirm split; no reselection).  
Stress with `validate_locked_plus_strict3_robustness.py` (models × splits/noise/aug).  
Artifacts: `ml/outputs/locked_plus_strict3_validation/`, `ml/outputs/locked_plus_strict3_robustness/`,
`ml/outputs/plus3_no_new_data_suite/`, `ml/outputs/plus3_settings_sweep/`,
`ml/outputs/plus3_remaining_stress/`,
`ml/outputs/PLUS3_COMPREHENSIVE_REPORT.md` (full synthesis: features/selection/validation/trust),
`ml/outputs/FINAL_PLAIN_LANGUAGE_REPORT.md` (plain-language summary).

### In-distribution augmentation rules

1. Generate/accept synthetics from **train/explore originals only**.
2. **Confirm/test = original episodes only** (never synthetic).
3. OOD gate: same-label Mahalanobis + feature box around train cloud.
4. Prefer feature-space mild local Gaussian / mixup; raw trajectory-cache rows are often outside the locked-feature hull and get rejected (by design).
