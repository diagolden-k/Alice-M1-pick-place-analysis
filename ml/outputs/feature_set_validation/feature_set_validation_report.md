# Feature-set validation: fixed17 / pool40 / stable9

Optimistic full-data top-|d| protocol은 제외. 피처셋마다 동일 검증 절차.

## Feature sets

- **fixed17** (17): pre-specified physics-17, 전부 사용
- **pool40_fixed** (40): physics-40 전부 사용
- **pool40_honest15**: pool40에서 fold마다 train-only top-15 (|d|, |r|<0.70 prune)
- **stable9** (9): subset-stability min_freq≥0.6 고정 리스트 *(soft leakage caveat)*

## Protocols

1. Stratified 5-fold OOF (inner val로 C 선택)
2. Leave-one-out OOF
3. Repeated TVT 60/20/20 × 40 (C는 validation만)
4. Permutation null (5-fold Acc, n=200)
5. Dissimilar GroupKFold (pool40 공간 KMeans k=4)

## Results table

    feature_set   model  cv5_acc  cv5_f1  loo_acc  tvt_test_acc_mean  tvt_test_acc_std  tvt_gap_train_test  dissimilar_group_acc  perm_pvalue  feature_jaccard
        fixed17  logreg    0.938   0.945    0.875              0.870             0.097               0.065                 0.750        0.005            1.000
        fixed17 svm_rbf    0.812   0.847    0.833              0.823             0.117               0.127                 0.750        0.005            1.000
   pool40_fixed  logreg    0.833   0.846    0.812              0.785             0.133               0.176                 0.792        0.005            1.000
   pool40_fixed svm_rbf    0.833   0.862    0.833              0.775             0.135               0.191                 0.729        0.005            1.000
pool40_honest15  logreg    0.917   0.926    0.833              0.797             0.169               0.151                 0.750        0.005            0.609
pool40_honest15 svm_rbf    0.792   0.821    0.812              0.785             0.142               0.165                 0.667        0.005            0.609
        stable9  logreg    0.896   0.906    0.896              0.907             0.089               0.023                 0.896        0.005            1.000
        stable9 svm_rbf    0.833   0.857    0.854              0.850             0.104               0.092                 0.854        0.005            1.000

## Ranking (LogReg, by TVT test Acc mean)

1. **stable9**: TVT 0.907±0.089, 5-fold 0.896, LOO 0.896, dissimilar 0.896, perm p=0.0050
2. **fixed17**: TVT 0.870±0.097, 5-fold 0.938, LOO 0.875, dissimilar 0.750, perm p=0.0050
3. **pool40_honest15**: TVT 0.797±0.169, 5-fold 0.917, LOO 0.833, dissimilar 0.750, perm p=0.0050
4. **pool40_fixed**: TVT 0.785±0.133, 5-fold 0.833, LOO 0.812, dissimilar 0.792, perm p=0.0050

## Interpretation

- Majority baseline ≈ 0.5625.
- fixed17 / stable9는 피처가 고정이라 fold 선택 누수는 없음(단 stable9는 리스트 자체 soft leakage).
- pool40_fixed는 차원이 커서 N=48에서 보통 fixed17/stable9보다 약하거나 비슷.
- pool40_honest15는 풀을 후보로만 쓰고 train에서 고르므로, pool40의 공정 사용법에 가깝다.
- Dissimilar group Acc가 크게 떨어지면 분포 이동(스타일 다른 episode)에 취약.

## Artifacts

- `feature_set_comparison.csv`
- `tvt_raw.csv`
- `permutation_summary.csv`
- `dissimilar_group_summary.csv`
- `feature_set_validation_summary.json`
- `feature_set_comparison.png`