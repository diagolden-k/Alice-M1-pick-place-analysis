# 누수 제외 선별 × test 개수 스윕

작성: 2026-12-02 (Asia/Seoul)  
스크립트: `ml/strict5/code/leakfree_ntest_sweep.py`  
프로토콜: 각 seed마다 **층화 hold-out n_test → 남은 train에서만 Strict-like 선별 → 같은 train으로 학습 → hold-out test 평가**

게이트: physics allowlist, \|d\|≥0.55, BH-FDR q≤0.10, bootstrap stab≥0.35, corr prune, k≤5  
반복: **n_test ∈ {4,6,8,10,12,16,20} × 30 seeds**

비교용 `frozen Strict5`: 같은 split에서 역사적 Strict5 목록으로만 학습·평가 (선택에는 test 안 쓰지만 **목록 자체는 soft leakage**).

---

## 1. 한줄 결론

| 관측 | 내용 |
| --- | --- |
| Test를 키우면 (train↓) | 누수 제외 선별 Acc가 **~0.83 → ~0.70**으로 내려감 |
| 선택 안정성 | shortlist Jaccard **0.62 → 0.21**, Strict5 재등장율 **0.84 → 0.49** |
| Frozen Strict5 | 같은 split에서 Acc **~0.87–0.92**로 비교적 평탄 → 목록이 이미 고정된 이점 + soft leakage |
| 누수 제외 vs frozen 격차 | n_test 작을 때 ~9–12%p, n_test≥12에서 **~16–19%p**로 벌어짐 |

즉 **test를 크게 잡을수록(선택용 train이 작아질수록) “정직하게 다시 고른” 피처의 test Acc와 안정성이 함께 나빠진다.**

---

## 2. Test Acc (누수 제외 선별)

| n_test | n_train | Acc mean±std | q05 | median | Fail-rec mean | Frozen Strict5 Acc mean |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 44 | 0.775±0.221 | 0.500 | 0.750 | 0.767 | 0.875 |
| 6 | 42 | **0.828±0.111** | 0.667 | 0.833 | 0.756 | 0.917 |
| 8 | 40 | 0.754±0.169 | 0.500 | 0.750 | 0.694 | 0.875 |
| 10 | 38 | 0.783±0.142 | 0.545 | 0.800 | 0.783 | 0.870 |
| 12 | 36 | 0.711±0.141 | 0.492 | 0.708 | 0.693 | 0.886 |
| 16 | 32 | **0.696±0.132** | 0.466 | 0.719 | 0.690 | 0.883 |
| 20 | 28 | 0.719±0.081 | 0.570 | 0.700 | 0.678 | 0.882 |

고정 상대 Test8 (선택=나머지 40, 1회): 누수 제외 숏리스트 Acc **1.000** (n=8 점추정; 랜덤 n=8 평균 0.754와 별개).

---

## 3. 선별 안정성 · Strict5 재등장

| n_test | mean Jaccard | Strict5 coverage (5개 중 평균 비율) | STRICT tier / STRONG |
| ---: | ---: | ---: | ---: |
| 4 | 0.622 | 0.840 | 30 / 0 |
| 6 | 0.595 | 0.833 | 30 / 0 |
| 8 | 0.511 | 0.787 | 27 / 3 |
| 10 | 0.537 | 0.787 | 28 / 2 |
| 12 | 0.362 | 0.667 | 29 / 1 |
| 16 | 0.255 | 0.520 | 21 / 9 |
| 20 | 0.208 | 0.493 | 20 / 10 |

train이 줄면 FDR·stab을 동시에 통과하기 어려워 **STRONG 폴백이 늘고**, 숏리스트가 seed마다 크게 흔들린다.

---

## 4. 피처별 숏리스트 빈도 (n_test별)

| Feature | n4 | n6 | n8 | n10 | n12 | n16 | n20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `approach_track_err_std` | 1.00 | 1.00 | 1.00 | 1.00 | 0.93 | 0.93 | 0.77 |
| `novel_finger_sync_at_grasplift_mean` | 0.97 | 0.93 | 0.87 | 0.97 | 0.63 | 0.40 | 0.57 |
| `novel_lift_closure_slope` | 0.83 | 0.77 | 0.77 | 0.73 | 0.70 | 0.30 | 0.43 |
| `novel_post_release_omega_max` | 0.90 | 0.83 | 0.67 | 0.63 | 0.60 | 0.43 | 0.37 |
| `carry_right_vy_mean` | 0.50 | 0.63 | 0.63 | 0.60 | 0.47 | 0.53 | 0.33 |
| `novel_palm_roll_place_std` | 0.20 | 0.23 | 0.23 | 0.30 | 0.27 | 0.27 | 0.17 |
| `carry_right_vz_mean` | 0.13 | 0.23 | 0.13 | 0.33 | 0.13 | 0.20 | 0.20 |

- **track_err**는 test를 키워도  persistently 높음 (n20에서도 77%).  
- **finger_sync / lift_slope / omega**는 train이 줄면 빈도 급락 (특히 n16).  
- Near-miss들이 빈자리를 채우며 Jaccard가 무너짐.

---

## 5. 해석

1. **정직한 선별 Acc의 “달콤점”**은 이 N=48에서 **n_test≈6–10** 부근(평균 Acc ~0.75–0.83, Jaccard≳0.5).  
2. **n_test≥12**면 선택용 표본이 너무 작아 게이트가 흔들리고, 누수 제외 Acc가 ~0.70까지 떨어짐.  
3. Frozen Strict5가 같은 holdout에서 더 높은 것은 “목록이 이미 좋은 피처를 알고 있음”(soft leakage + 과거 풀 지식)을 보여 주며, **누수 제외 성능의 상한이 아님**.  
4. 대외 보고: n_test를 키운다고 일반화가 자동으로 좋아지지 않음 — **선택에 쓸 train 크기**와 함께 설계해야 함.

산출물: `sweep_summary.csv`, `sweep_raw.csv`, `feature_frequency_by_ntest.csv`, `strict5_freq_pivot.csv`, `summary.json`.
