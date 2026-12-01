# Leakage-safe protocol results

- Protocol: `leakage_safe_v1`
- Locked features (k=5): `approach_track_err_std`, `approach_speed_maxabs`, `lift_closure_std`, `carry_right_vy_mean`, `prop_retreat_burst_speed`
- Split: explore=31 / confirm=17 (stratified, seed=42)
- Model: LogReg, C=1.0 (tuned on explore inner CV only)

## Primary claim (confirm once)

- **Confirm Acc = 0.824** (F1=0.824, AUC=0.943)
- Bootstrap 95% CI (Acc): **[0.588, 1.000]**
- Majority baseline = 0.562; lift = +0.261

## Secondary (uncertainty / sanity)

- Locked LOO Acc = 0.896 (F1=0.906)
- Explore inner-CV Acc = 0.876
- Permutation p(acc) = 0.0025 (null mean=0.501)

## Quality metric (no circular P blend)

- Weights/directions fit on explore only; scored on confirm.
- corr(quality, label) on confirm = **0.695**

## Caveats

- Feature identities carry historical soft leakage from earlier shortlists on these 48 episodes.
- Confirm Acc is the primary internal claim; still not an external holdout.
- Deploy model refit on all data is for inference convenience only — do not cite its in-sample Acc.

## Artifacts

- `leakage_safe_summary.json`
- `explore_confirm_split.csv`
- `confirm_predictions.csv`
- `quality_metric_explore_fit.json`
- `explore_fit_logreg.joblib` / `locked_logreg.joblib`
- `confirm_vs_baseline.png`

## Verdict

```
locked_signal_with_confirm_ci
```
