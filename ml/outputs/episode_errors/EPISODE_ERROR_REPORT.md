# 에피소드별 오분류 분석 (고정 vs 자유 선별 × n_test)

작성: 2026-12-02 (Asia/Seoul)  
스크립트: `ml/strict5/code/episode_error_analysis.py`

## 프로토콜

에피소드 `e`의 **error_rate** =  
`P(예측 틀림 | e가 stratified test에 포함됨)`

| 설정 | 내용 | seeds |
| --- | --- | ---: |
| `fixed_strict5` | Strict5 고정 | 80 |
| `fixed_locked5` | Locked5 고정 | 80 |
| `free_select` | train에서만 Strict-like 게이트 → top-5 | 24 |
| LOO | 고정 피처 leave-one-out (1회/에피소드) | — |

n_test ∈ {4, 8, 12, 16, 20}

---

## 1. 한줄 결론

1. **항상 틀리는 “구조적 하드” 3개**: ep **2**(성공), **24**(성공), **44**(실패) — 고정/자유 모두 error≈1.0  
2. **모델 의존 하드**: Strict만 틀리는 **13**(실패), Locked만 틀리는 **34·15**(Test8)  
3. **n_test를 키우면** 구조적 하드는 그대로이고, 경계 에피소드(20, 35, …)의 error_rate가 **오히려 올라가는** 경우가 많음 → “작은 test의 꼬리”와 별개로, 큰 train 제거로 경계점이 더 잘 드러남  
4. 오분류 유형은 대체로 **FN(성공→실패 예측) ≥ FP** (특히 Locked5)

---

## 2. Acc 요약 (참고)

| protocol | n_test=4 | 8 | 12 | 16 | 20 |
| --- | ---: | ---: | ---: | ---: | ---: |
| fixed_strict5 | 0.913 | 0.875 | 0.870 | 0.876 | 0.874 |
| fixed_locked5 | 0.903 | 0.872 | 0.881 | 0.872 | 0.874 |
| free_select | 0.844 | 0.755 | 0.722 | 0.708 | 0.704 |

자유 선별은 train이 줄수록(큰 n_test) Acc가 더 떨어짐 — **선택 불안정**.

---

## 3. 가장 자주 틀리는 에피소드

| episode | label | Test8? | Strict err | Locked err | Free err | mean | LOO |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **2** | 1 success | | **1.00** | **1.00** | **1.00** | 1.00 | Strict·Locked FN |
| **44** | 0 fail | | **1.00** | **1.00** | **1.00** | 1.00 | Strict·Locked FP |
| **24** | 1 success | | **1.00** | **1.00** | 0.94 | 0.98 | Strict·Locked FN |
| **13** | 0 fail | | **1.00** | 0.08 | 0.85 | 0.64 | Strict FP만 |
| **34** | 1 success | ✓ | 0.07 | **0.99** | 0.40 | 0.49 | Locked FN |
| **20** | 1 success | | 0.44 | 0.28 | 0.63 | 0.45 | — |
| **15** | 0 fail | ✓ | **0.00** | **0.86** | 0.44 | 0.43 | Locked FP |
| **40** | 1 success | | 0.36 | 0.02 | 0.71 | 0.36 | — |
| **35** | 0 fail | | 0.41 | 0.00 | 0.59 | 0.33 | — |
| **33** | 1 success | | 0.33 | 0.06 | 0.52 | 0.30 | — |

### 왜 틀리나 (같은 라벨 대비 z)

| ep | 패턴 |
| --- | --- |
| 2 (성공인데 실패처럼) | finger_sync −2.4, lift_closure_slope −1.6, approach_speed +2.4 → **성공인데 grasp/lift가 불안정** |
| 24 (성공인데 실패처럼) | approach_track_err +2.3, omega_max −1.8, finger_sync −1.3 → **approach 흔들림** |
| 44 (실패인데 성공처럼) | finger_sync +2.3, omega +1.5, vy −1.3 → **실패인데 손가락·릴리즈가 ‘좋은’ 쪽** |
| 13 (Strict 전용 FP) | finger_sync +1.3 등 Strict 축이 성공 방향 → Locked의 retreat/speed가 구제 |
| 15 (Locked 전용 FP, Test8) | lift_closure_std +2.7, retreat_burst +2.1 → Locked 피처가 실패를 성공으로 |
| 34 (Locked 전용 FN, Test8) | carry_right_vy +1.7 등 → Locked가 성공을 실패로 |

---

## 4. n_test를 줄이거나 늘릴 때

### 구조적 하드 (2, 24, 44)
모든 n_test에서 error≈1.0. **test 크기와 무관** — 피처 공간에서 라벨과 반대쪽에 있음.

### 경계 에피소드 — 큰 test에서 더 자주 틀림
예: Strict ep20: n4=0.0 → n20=0.59; Strict ep35: 0.0 → 0.53  
해석: n_test가 커지면 train에서 그 점(또는 유사점)이 빠져 경계가 흔들림.  
“작은 test의 min/q05 하락”과는 **다른 메커니즘**(평가 분산 vs 학습 샘플 손실).

### 자유 선별
전반적으로 하드 집합이 넓어짐(11, 23, 28, 48 등).  
n_test↑ → Acc↓와 함께, 선택 목록이 바뀌어 **고정 모델보다 더 많은 에피소드를 간헐적으로 틀림**.

---

## 5. 오분류 유형 (wrong 중 비율)

| protocol | FN (succ→fail pred) | FP (fail→succ pred) |
| --- | ---: | ---: |
| fixed_strict5 | 57% | 43% |
| fixed_locked5 | 64% | 36% |
| free_select | 53% | 47% |

성공을 실패로 보는 FN이 약간 우세(특히 Locked).

---

## 6. 실무 시사점

1. Acc를 더 올리려면 **ep 2·24·44** 같은 반례를 설명하는 메커니즘/피처가 필요 (현재 Strict·Locked 공통 사각).  
2. Test8의 **15·34**는 Locked와 Strict가 **서로 다른 쪽을 틀림** → 프로토콜 비교 시 이 두 점이 점수 차이를 만듦.  
3. n_test만 키운다고 하드 에피소드가 사라지지 않음; 오히려 경계점 error_rate는 올라갈 수 있음.  
4. 자유 선별은 평균 Acc는 낮지만, “고정 목록이 못 잡는 점”을 가끔 맞추기도 함(예: Strict의 13을 Locked는 맞춤 — 피처 세트가 다르면 하드셋이 갈림).

산출물: `episode_hardness_wide.csv`, `episode_error_by_ntest.csv`, `loo_predictions.csv`, `trial_predictions.csv`, `summary.json`.
