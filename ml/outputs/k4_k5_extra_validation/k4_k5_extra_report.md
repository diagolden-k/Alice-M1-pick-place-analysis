# Extra validation: k4_uni_lofo & k5_stable_top

Same stress suite as stable9 (no new episodes).

## Side-by-side

         name  k  fixed_cv5  fixed_loo  nested_topk_cv5  nested_topk_loo  soft_topk_delta_cv5  nested_stab_cv5  nested_stab_loo  soft_stab_delta_cv5  soft_stab_delta_loo  apparent  acc_632  acc_632plus  adv_mean  rand_mean  noise_s1  vote_agree  oob_maj  early_to_late  late_to_early                                               verdict
  k4_uni_lofo  4      0.875      0.812            0.646            0.583                0.229            0.688            0.604                0.188                0.208     0.896    0.842        0.842     0.810      0.850     0.742       0.929    0.833          0.833          0.875   k4_uni_lofo_signal_present_but_shortlist_optimistic
k5_stable_top  5      0.875      0.896            0.625            0.604                0.250            0.708            0.604                0.167                0.292     0.917    0.870        0.870     0.854      0.892     0.717       0.941    0.896          0.833          0.792 k5_stable_top_signal_present_but_shortlist_optimistic
      stable9  9      0.875      0.896              NaN              NaN                  NaN            0.729            0.750                0.146                0.146     0.938    0.877        0.877     0.852      0.867     0.750       0.909    0.896          0.917          0.792            stable9_signal_present_but_optimistic_list

## Feature lists

- **k4_uni_lofo**: `carry_right_vy_mean`, `approach_speed_maxabs`, `approach_track_err_std`, `lift_closure_std`
  - verdict: `k4_uni_lofo_signal_present_but_shortlist_optimistic`
  - soft Δ (fixed−nested pool topk): 5fold=0.229, LOO=0.229
  - soft Δ (fixed−nested stability): 5fold=0.188, LOO=0.208
  - bootstrap .632=0.842, .632+=0.842 (apparent=0.896)
  - adversarial Acc=0.810 vs random=0.850
- **k5_stable_top**: `carry_right_vy_mean`, `approach_speed_maxabs`, `approach_track_err_std`, `lift_closure_std`, `prop_retreat_burst_speed`
  - verdict: `k5_stable_top_signal_present_but_shortlist_optimistic`
  - soft Δ (fixed−nested pool topk): 5fold=0.250, LOO=0.292
  - soft Δ (fixed−nested stability): 5fold=0.167, LOO=0.292
  - bootstrap .632=0.870, .632+=0.870 (apparent=0.917)
  - adversarial Acc=0.854 vs random=0.892

## Per-set details

### k4_uni_lofo

- Fixed: 5-fold **0.875**, LOO **0.812**
- Nested pool top-4: 5-fold **0.646**, LOO **0.583**, soft Δ 5fold=0.229, LOO=0.229
- Nested stability k=4: 5-fold **0.688**, LOO **0.604**, soft Δ 5fold=0.188, LOO=0.208
- .632 / .632+: **0.842** / **0.842** (apparent 0.896)
- Adversarial vs random: 0.810 vs 0.850
- Vote agreement / OOB: 0.929 / 0.833
- Episode-order: early→late 0.8333333333333334, late→early 0.875

LOFO:
               dropped  accuracy       f1  delta_acc
                (none)  0.812500 0.836364   0.000000
   carry_right_vy_mean  0.812500 0.830189   0.000000
 approach_speed_maxabs  0.812500 0.830189   0.000000
approach_track_err_std  0.770833 0.792453  -0.041667
      lift_closure_std  0.770833 0.784314  -0.041667

### k5_stable_top

- Fixed: 5-fold **0.875**, LOO **0.896**
- Nested pool top-5: 5-fold **0.625**, LOO **0.604**, soft Δ 5fold=0.250, LOO=0.292
- Nested stability k=5: 5-fold **0.708**, LOO **0.604**, soft Δ 5fold=0.167, LOO=0.292
- .632 / .632+: **0.870** / **0.870** (apparent 0.917)
- Adversarial vs random: 0.854 vs 0.892
- Vote agreement / OOB: 0.941 / 0.896
- Episode-order: early→late 0.8333333333333334, late→early 0.7916666666666666

LOFO:
                 dropped  accuracy       f1  delta_acc
                  (none)  0.895833 0.905660   0.000000
     carry_right_vy_mean  0.833333 0.851852  -0.062500
   approach_speed_maxabs  0.875000 0.888889  -0.020833
  approach_track_err_std  0.833333 0.840000  -0.062500
        lift_closure_std  0.791667 0.800000  -0.104167
prop_retreat_burst_speed  0.812500 0.836364  -0.083333

## Interpretation

- Nested pool top-k는 shortlist를 **매 fold 재선택**한 하한(고정 리스트 soft leakage 아날로그).
- k5가 k4보다 fixed·.632·adversarial에서 높고 soft Δ가 작으면 **5개가 더 안정**.
- soft Δ가 크고 nested≪fixed이면 shortlist 숫자는 낙관적 → nested/.632를 함께 보고.

## Artifacts

- `k4_k5_extra_comparison.csv`
- `k4_k5_extra_summary.json`
- `k4_k5_extra_comparison.png`
- `k4_uni_lofo/`, `k5_stable_top/` per-set tables