# Alice M1 Pick-and-Place Tip-over Classification — Validation Report

**Date:** 2026-05-01 (Asia/Seoul)  
**Dataset:** 48 episodes (27 success / 21 fail)  
**Task:** tip-over success/fail classification from trajectory features  
**Branch:** `cursor/validation-generalization-334b`

---

## 1. Executive summary

| Question | Answer |
|----------|--------|
| Is there a real success/fail signal? | **Yes** (label-shuffle p ≈ 0.01–0.03) |
| Was the original ~94% trustworthy? | **No** — optimistic selection leakage |
| Fair same-setup estimate (honest CV / train-only reselect) | **≈ 0.70–0.75** |
| Best practical constrained setup | Physics pool **30–40** + LogReg, **no augmentation** |
| Stable features to prefer | **9** subset-stable features (min sel freq ≥ 0.60) |
| Soft leakage remaining? | **Yes** — fixed stable-9 TVT scores (~0.83–0.87) are ~0.12 optimistic vs train-only reselect (~0.71) |

**Bottom line:** Tip-over is linearly separable with physics features, but reported scores above ~80% on fixed stable-9 partly reflect *selection optimism*. Use **~71%** as the honest generalization estimate until an external holdout is available.

---

## 2. Data and protocol

- **N = 48** stratified episodes (success 56.25%, fail 43.75%).
- Majority baseline ≈ **0.5625**.
- Feature universe ≈ **300+** engineered trajectory stats; analysis constrained to physics-grounded pools (17 → 40 → 70), not the full universe.
- Selection: Cohen’s |d| ranking + correlation prune (typically |r| ≥ 0.70).
- Models compared: LogReg, SVM-linear, SVM-RBF, KNN (+ Ridge/RF/GB in sweeps).
- Preferred model for generalization: **LogReg** (linear; smallest similar−dissimilar gap).

---

## 3. Timeline of findings

### 3.1 Feature exclusion (physics allowlist)

Non-physical / redundant features were excluded. Best composite strategy:

| Strategy | n | SVM | LogReg | mean\|corr\| | physics cov. |
|----------|---|-----|--------|-------------|--------------|
| **physics_allowlist** | 17 | 0.875 | **0.938** | 0.26 | 1.00 |
| corr_prune_0.70 | 14 | 0.896 | 0.896 | 0.28 | 0.67 |
| none_top25 | 25 | 0.833 | 0.812 | 0.39 | 0.67 |

Physics allowlist (17) became the baseline constrained set.

### 3.2 Optimistic vs honest validation

| Protocol | Accuracy | Note |
|----------|----------|------|
| Optimistic 5-fold (global top-25) | **0.938** | selection leakage |
| Honest fold-wise top-25 (full pool) | **0.708** | fairer |
| Honest LOO | 0.688 | |
| Nested CV (optimistic feats) | 0.875 | |
| Fixed 10 domain feats 5-fold | 0.812 | |
| Feature Jaccard across folds | 0.26 | unstable selection |
| Permutation (honest) | p ≈ 0.01 | signal present |

**Verdict then:** `signal_present_but_uncertain` — real signal, inflated headline score.

### 3.3 Constrained honest selection

Constraining the selection pool recovered accuracy while keeping honesty:

| Policy | Accuracy |
|--------|----------|
| fixed_physics17 | **0.875** |
| honest_corr085_physics17 | 0.854 |
| honest_top25_full267 | 0.625 |

Unconstrained fold top-25 contained only ~30% physics17 members on average → unconstrained low scores were largely **selection chaos**, not absent signal.

### 3.4 Expanded physics pools (17 → 70 → full)

Honest LogReg + corr0.70 peak by pool size:

| Pool size | Peak honest acc | Peak k | Jaccard |
|-----------|-----------------|--------|---------|
| 17 | 0.896 | 12 | 0.84 |
| 30 | **0.938** | 17 | 0.72 |
| 40 | 0.917 | 15 | 0.61 |
| 70 | 0.917 | 17 | 0.51 |
| 150 | 0.833 | 17 | 0.50 |
| 302 (full) | 0.771 | 20 | 0.33 |

**Sweet spot:** pool **30–40**. Larger pools dilute stability (Jaccard↓) and eventually hurt accuracy.

### 3.5 Similarity vs dissimilar splits

Feature-space clusters (cosine): within ≈ 0.79, between ≈ 1.08.

| Protocol (fixed physics17) | Acc |
|----------------------------|-----|
| mixed stratified | 0.875 |
| similar (NN train) | 0.875 |
| dissimilar (group-K) | **0.646** |

Sweep (1008 combos): similar > mixed > dissimilar. Large leave-cluster-out can drop dissimilar to ~0.58–0.59.  
**LogReg** nearly closed the similar−dissimilar gap; **SVM-RBF / KNN** overfit local neighborhoods.

### 3.6 Trajectory augmentation

| Level | honest40 mean acc | vs none |
|-------|-------------------|---------|
| **none** | **0.880** | — |
| light | 0.870 | −0.01 |
| medium | 0.870 | −0.01 |
| heavy | 0.792 | **−0.09** |

Heavy augmentation hurts. **No augmentation** is preferred.

### 3.7 Subset feature stability → Stable-9

Partial-data selection (50–90% subsets, k=15, corr≥0.7):

| Train fraction | Jaccard vs full shortlist | Holdout acc |
|----------------|---------------------------|-------------|
| 50% | 0.52 | 0.808 |
| 70% | 0.60 | 0.822 |
| 90% | 0.81 | 0.850 |

**Stable-9** (min selection frequency ≥ 0.60 across subset fractions):

1. `approach_speed_maxabs` — approach max |speed|
2. `approach_track_err_std` — approach tracking-error std (|d|=1.28, rank 1)
3. `lift_closure_std` — gripper closure variability in lift
4. `prop_tilt_pitch_release` — object pitch at release
5. `carry_right_vy_mean` — carry lateral velocity (|d|=1.04, rank 2)
6. `carry_right_track_err_std` — carry tracking-error std
7. `prop_retreat_burst_speed` — retreat burst speed
8. `carry_right_vz_mean` — carry vertical velocity
9. `lift_duration` — lift phase duration

Unstable among full-data top-15: e.g. `grasp_acc_mag_mean` (min freq &lt; 0.40).

### 3.8 Train : Val : Test (stable-9)

**60:20:20**, 40 repeats:

| Model | Test mean | Train−Test gap |
|-------|-----------|----------------|
| **LogReg** | **0.860** | 0.074 |
| SVM-linear | 0.858 | 0.085 |
| KNN | 0.815 | 0.185 |
| SVM-RBF | 0.780 | 0.174 |

Feature-set comparison (LogReg, same split):

| Set | n | Test mean |
|-----|---|-----------|
| **stable-9** | 9 | **0.860** |
| physics17 | 17 | 0.855 |
| pool40 | 40 | 0.825 |

### 3.9 Ratio sweeps

#### Standard ratios (LogReg)

| Ratio | n_train / n_test | Test mean | Train−Test gap |
|-------|------------------|-----------|----------------|
| **50:25:25** | 24 / 12 | **0.877** | 0.056 |
| 70:10:20 | 33 / 10 | 0.875 | 0.056 |
| 70:15:15 | 32 / 8 | 0.869 | 0.064 |
| 60:20:20 | 28 / 10 | 0.860 | 0.074 |
| 80:10:10 | 38 / 5 | 0.850 | 0.085 |
| 34:33:33 | 16 / 16 | 0.827 | 0.117 |

#### Larger test (LogReg)

| Ratio | Test % | Test mean |
|-------|--------|-----------|
| 50:20:30 | 30 | 0.867 |
| 40:20:40 | 40 | 0.865 |
| 40:10:50 | 50 | 0.852 |
| **30:10:60** | **60** | **0.830** |
| 25:15:60 | 60 | 0.817 |

Even with test ≈ 60%, fixed stable-9 LogReg stayed above 0.80 — which triggered the audit below.

### 3.10 Audit: is test=60% &gt; 80% suspicious?

| Check | Result |
|-------|--------|
| Train/Val/Test index overlap | **0** (no hard leakage) |
| Majority on test | ≈ 0.55 |
| Model lift vs majority | **+0.28** |
| Label-shuffle null | ≈ 0.50; real ≈ 0.83; **p ≈ 0.03** |
| LOO stable-9 | 0.896 |
| Best univariate LOO | `carry_right_vy_mean` **0.75** |
| Fixed stable-9 test | **0.830** |
| **Train-only reselect-9** test | **0.710** |
| Soft-leakage delta | **≈ 0.12** |

**Verdict:** `plausible_but_stable9_has_soft_leakage`

- No implementation bug / hard leakage.
- High scores are partly **soft leakage**: stable-9 were chosen with all 48 episodes in the subset-stability study.
- Fairer number under the same large-test regime: **≈ 0.71**.

---

## 4. Recommended numbers to cite

| Purpose | Cite |
|---------|------|
| Optimistic upper bound (leaky) | 0.88–0.94 |
| Fixed stable-9 TVT (mild soft leakage) | 0.83–0.87 |
| **Honest / train-only reselect (preferred)** | **≈ 0.70–0.75** |
| Dissimilar / leave-cluster (harder) | ≈ 0.60–0.65 |
| Chance / majority | ≈ 0.50–0.56 |

---

## 5. Recommended operating setup

1. **Features:** Stable-9 (or physics pool 30–40 with honest corr-prune).
2. **Model:** Logistic Regression (prefer over SVM-RBF).
3. **Augmentation:** none.
4. **Validation:** fold-wise / train-only selection; report train-only reselect when using any globally filtered shortlist.
5. **Do not** treat fixed stable-9 TVT &gt; 0.80 as fully clean generalization.

---

## 6. Feature interpretation (Stable-9)

| Feature | Phase | Physical meaning | Why it matters for tip-over |
|---------|-------|------------------|-----------------------------|
| `approach_track_err_std` | approach | Tracking error variability | Unstable approach → poor grasp setup |
| `approach_speed_maxabs` | approach | Peak approach speed | Hard contact / overshoot risk |
| `lift_closure_std` | lift | Gripper closure jitter | Loose/unstable grasp during lift |
| `lift_duration` | lift | Time to lift | Hesitation or struggle lifting |
| `carry_right_vy_mean` | carry | Lateral transport velocity | Sideways motion linked to tipping |
| `carry_right_vz_mean` | carry | Vertical transport velocity | Vertical dynamics while carrying |
| `carry_right_track_err_std` | carry | Tracking error in carry | Path instability during transport |
| `prop_tilt_pitch_release` | place | Object pitch at release | Direct tip-over geometry at place |
| `prop_retreat_burst_speed` | retreat | Speed burst after place | Aggressive retreat can disturb object |

---

## 7. Limitations

1. **N=48** — all estimates have wide split-to-split variance (test std often ~0.08–0.12).
2. **No external holdout** from a new recording day / setup → cannot claim deploy-ready accuracy.
3. **Soft leakage** in any feature list chosen with all episodes (including Stable-9).
4. Similar-split scores overstate robustness to distribution shift; dissimilar/group-K is the stress test.
5. Physics pool membership is expert-curated; expanding beyond ~40 without constraint reintroduces selection noise.

---

## 8. Artifact index

| Experiment | Output directory |
|------------|------------------|
| Feature exclusion | `ml/outputs/feature_exclusion/` |
| Optimistic vs honest validation | `ml/outputs/validation/` |
| Constrained honest CV | `ml/outputs/honest_constrained/` |
| Expanded physics pool | `ml/outputs/expanded_physics_pool/` |
| Honest k sweep | `ml/outputs/honest_k_sweep/` |
| Pool-size honest | `ml/outputs/pool_size_honest/` |
| Similarity splits | `ml/outputs/similarity_splits/` |
| Similarity sweep | `ml/outputs/similarity_split_sweep/` |
| Augmentation levels | `ml/outputs/augmentation_levels/` |
| Subset stability → Stable-9 | `ml/outputs/subset_feature_stability/` |
| Stable-9 TVT | `ml/outputs/stable_features_tvt/` |
| TVT ratio sweep | `ml/outputs/tvt_ratio_sweep/` |
| Large-test sweep | `ml/outputs/tvt_large_test_sweep/` |
| Large-test audit | `ml/outputs/tvt_large_test_audit/` |

---

## 9. One-paragraph conclusion

Alice M1 tip-over labels contain a reproducible physics signal. Constraining selection to a physics pool of roughly 30–40 features (or the 9 subset-stable features) with Logistic Regression and no augmentation yields the most credible performance. Headline scores near 90% from global feature ranking or fixed Stable-9 TVT are optimistic; after honest fold-wise or train-only reselection the expected accuracy on new episodes from the same setup is about **70–75%**, falling toward **60–65%** under dissimilar cluster holdouts. There is no hard train/test leakage bug; the remaining optimism is soft feature-selection leakage, which must be acknowledged when citing scores above 80%.
