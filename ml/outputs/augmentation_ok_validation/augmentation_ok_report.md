# Is the augmentation OK?

Method under test: `local_gauss_mild` (locked k=5, train-only, originals-only eval)

## Verdict: `augmentation_acceptable_with_caveats`

Checks passed: **10/10**

## Checklist

- PASS: `no_explore_confirm_overlap`
- PASS: `indist_keep_rate`
- PASS: `indist_maha`
- PASS: `indist_mean_shift`
- PASS: `label_agreement`
- PASS: `confirm_not_worse_2pp`
- PASS: `synth_only_ge_majority`
- PASS: `shuffle_not_better`
- PASS: `paired_noninferior_saved`
- PASS: `paired_noninferior_fresh`

## Evidence

- Keep-rate=0.742, Maha p95=1.816 (gate 3.5)
- Synth label agreement with real-only model=0.913
- Confirm Acc none=0.765 → aug=0.882 (Δ=+0.118)
- Synth-only → confirm Acc=0.941; shuffled-synth hybrid=0.882
- Saved repeats non-inferiority p=1.897e-06
- Fresh 30-pair Δ mean=-0.002, non-inferiority p=0.02407

## Interpretation

Mild local-Gaussian augmentation stays near the train cloud, does not leak confirm episodes, and is statistically non-inferior to no-aug on repeated holdouts. Use it for smoother training; still cite original-only confirm metrics.

## Caveats

- KS tests may flag mild local differences even for acceptable near-manifold noise.
- Feature-space aug has no trajectory parent IDs; leakage check is via explore-only generation + original-only confirm.
- Acceptable ≠ deploy-ready; external episodes still required.
