# Robustness: locked5 vs +strict3 (models × data variants)

Frozen features from `LOCKED_PLUS_STRICT3.json`. No reselection.

## Verdict: **plus3_helps_under_protocol_logreg_tuned_mixed_for_untuned_alt_models**

### Takeaway

- Under **protocol-style LogReg with C tuned on train**, plus3 improves frozen confirm (0.824→0.941) and is competitive/better on random splits.
- Across **untuned alternate models**, results are **mixed**: RF / LogReg(C=0.1) / NB / LinearSVC improve confirm; Ridge / ExtraTrees regress; several tie.
- Tree models (esp. GBDT) do **not** reliably benefit from the 3 novel adds on N=48 — stick to linear LogReg for this combo.

## 1) Frozen explore/confirm by model

```
             locked5  plus3  delta
model                             
gaussian_nb    0.882  0.941  0.059
rf             0.882  0.941  0.059
linear_svc     0.647  0.706  0.059
logreg_C0.1    0.882  0.941  0.059
knn3           0.882  0.882  0.000
logreg_bal     0.824  0.824  0.000
gbdt           0.824  0.824  0.000
extratrees     0.882  0.824 -0.059
ridge          0.824  0.765 -0.059
```

Confirm win/tie/loss (plus vs locked): **4/3/2**

## 2) Protocol LogReg with C tuning

```
feature_set   locked5  plus3  delta
model                              
logreg_tuned    0.765  0.941  0.176
```

Random splits (30×, train 65%, C tuned): locked=0.888, plus=0.902, Δ=+0.014, P(plus≥locked)=0.83

## 3) LOO by model

```
             locked5  plus3  delta
model                             
knn3           0.812  0.896  0.083
rf             0.812  0.875  0.062
extratrees     0.833  0.854  0.021
logreg_C0.1    0.896  0.896  0.000
gaussian_nb    0.854  0.854  0.000
logreg_bal     0.896  0.875 -0.021
ridge          0.896  0.875 -0.021
linear_svc     0.875  0.833 -0.042
gbdt           0.812  0.771 -0.042
```

## 4) Head-to-head mean ΔAcc by axis/model

```
        axis        model  n_pairs  locked_acc_mean  plus_acc_mean  delta_mean  delta_std  frac_plus_better  frac_plus_ge
augmentation           rf       30            0.745          0.788       0.043      0.080             0.500         0.867
augmentation  logreg_C0.1       30            0.865          0.847      -0.018      0.073             0.267         0.567
augmentation   logreg_bal       30            0.845          0.802      -0.043      0.052             0.100         0.367
     balance           rf       15            0.796          0.822       0.027      0.068             0.533         0.733
     balance   logreg_bal       15            0.880          0.867      -0.013      0.074             0.200         0.533
     balance   linear_svc       15            0.862          0.809      -0.053      0.074             0.067         0.467
  data_split           rf       20            0.809          0.838       0.029      0.098             0.400         0.750
  data_split  logreg_C0.1       20            0.900          0.900       0.000      0.037             0.200         0.800
  data_split   logreg_bal       20            0.894          0.871      -0.024      0.039             0.050         0.600
  data_split        ridge       20            0.885          0.844      -0.041      0.070             0.200         0.400
  data_split   linear_svc       20            0.879          0.821      -0.059      0.072             0.100         0.350
       model         knn3        3            0.843          0.905       0.062      0.045             0.667         1.000
       model           rf        3            0.850          0.890       0.040      0.029             0.667         1.000
       model  gaussian_nb        3            0.857          0.890       0.033      0.025             0.667         1.000
       model  logreg_C0.1        3            0.884          0.911       0.027      0.024             0.667         1.000
       model   linear_svc        3            0.785          0.798       0.013      0.041             0.667         0.667
       model   extratrees        3            0.857          0.858       0.001      0.043             0.667         0.667
       model   logreg_bal        3            0.865          0.865       0.000      0.017             0.333         0.667
       model        ridge        3            0.872          0.845      -0.027      0.024             0.000         0.333
       model         gbdt        3            0.830          0.795      -0.035      0.026             0.000         0.333
       noise           rf       45            0.749          0.814       0.065      0.095             0.622         0.867
       noise   logreg_bal       45            0.856          0.847      -0.009      0.063             0.244         0.689
       noise   linear_svc       45            0.810          0.779      -0.031      0.078             0.222         0.533
  train_size  logreg_C0.1       45            0.847          0.874       0.027      0.062             0.422         0.822
  train_size           rf       45            0.779          0.793       0.014      0.074             0.422         0.778
  train_size        ridge       45            0.837          0.827      -0.010      0.071             0.267         0.622
  train_size   logreg_bal       45            0.848          0.838      -0.011      0.054             0.156         0.711
  train_size   linear_svc       45            0.824          0.781      -0.043      0.080             0.156         0.511
tuned_logreg logreg_tuned       76            0.881          0.902       0.021      0.048             0.342         0.908
```

## Axes covered

- Models: LogReg (C=1,0.1,tuned), LinearSVC, Ridge, RF, ExtraTrees, GBDT, KNN, GaussianNB
- Data: frozen explore/confirm, LOO, CV5, random splits, train-size sweep, feature noise, train-only local-gauss aug, balanced undersample

Artifacts under `ml/outputs/locked_plus_strict3_robustness/`.
