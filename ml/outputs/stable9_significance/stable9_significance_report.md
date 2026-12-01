# Stable9 statistical significance (success vs fail)

N=48 (success=27, fail=21). Family size **m=9**.
Tests: Welch t, Mann–Whitney U, permutation mean-diff; BH-FDR & Holm within the 9 features.
Bootstrap B=5000 for mean-diff / Cohen's d CIs; permutation n=5000.

## Headline counts (α=0.05)

- Welch raw / FDR / Holm: **9** / **9** / **9**
- Mann–Whitney raw / FDR / Holm: **9** / **9** / **9**
- Permutation raw / FDR: **9** / **9**

- Significant @ Welch FDR: ['approach_track_err_std', 'carry_right_vy_mean', 'prop_retreat_burst_speed', 'lift_duration', 'carry_right_vz_mean', 'carry_right_track_err_std', 'approach_speed_maxabs', 'prop_tilt_pitch_release', 'lift_closure_std']
- Significant @ MW FDR: ['approach_track_err_std', 'carry_right_vy_mean', 'prop_retreat_burst_speed', 'lift_duration', 'carry_right_vz_mean', 'carry_right_track_err_std', 'approach_speed_maxabs', 'prop_tilt_pitch_release', 'lift_closure_std']
- Significant @ Welch raw only: []

## Per-feature table (sorted by |d|)

                  feature  mean_success  mean_fail  diff_mean  cohens_d  point_biserial_r  welch_p  welch_p_fdr  mannwhitney_p_fdr  perm_p_fdr  sig_welch_fdr  sig_mw_fdr
   approach_track_err_std        0.0310     0.0379    -0.0069   -1.2847           -0.5456   0.0002       0.0018             0.0021      0.0018           True        True
      carry_right_vy_mean       -0.0547    -0.0266    -0.0281   -1.0373           -0.4653   0.0006       0.0027             0.0044      0.0048           True        True
 prop_retreat_burst_speed        0.0798     0.0507     0.0291    0.9017            0.4156   0.0018       0.0055             0.0044      0.0048           True        True
            lift_duration        1.7025     2.3556    -0.6531   -0.8560           -0.3980   0.0068       0.0109             0.0080      0.0075           True        True
      carry_right_vz_mean       -0.0382    -0.0557     0.0175    0.8501            0.3956   0.0102       0.0127             0.0057      0.0067           True        True
carry_right_track_err_std        0.0353     0.0209     0.0144    0.8487            0.3951   0.0037       0.0083             0.0044      0.0075           True        True
    approach_speed_maxabs        0.1455     0.1761    -0.0305   -0.8241           -0.3854   0.0153       0.0153             0.0075      0.0072           True        True
  prop_tilt_pitch_release       -1.7752    -1.8362     0.0610    0.7772            0.3665   0.0113       0.0127             0.0159      0.0108           True        True
         lift_closure_std        0.0295     0.0208     0.0088    0.7719            0.3643   0.0073       0.0109             0.0159      0.0116           True        True

## Interpretation

- **Uncorrected (raw p<.05):** most/all stable9 features look significant — expected after selecting them for association.
- **Within-family FDR (m=9):** the honest question for this shortlist; count above is the key.
- **Full-library FDR (m≈267)** would be much stricter (earlier analysis: 0 features @ FDR0.05).
- Effect sizes: |d|≳0.8 ≈ large; several stable9 features are in that range.
- Normality/Levene p-values are diagnostic; prefer MW/permutation when Shapiro fails.
- Selection caveat: features were chosen with label-aware stability on the same 48 episodes → p-values are **optimistic** vs a pre-specified list.

## Artifacts

- `stable9_significance.csv`
- `stable9_significance_summary.json`
- `stable9_significance.png`
- `stable9_meandiff_forest.png`