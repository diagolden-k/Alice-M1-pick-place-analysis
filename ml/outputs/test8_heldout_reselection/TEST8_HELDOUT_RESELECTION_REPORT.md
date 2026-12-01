# 피처 선택 누수 지점 + Test8 제외 재선별 빈도

작성: 2026-12-01 (Asia/Seoul)  
스크립트: `ml/scripts/test8_heldout_reselection.py`  
Test8: episodes `{10, 15, 18, 26, 30, 34, 47, 48}` (fail 4 / succ 4)  
원 explore/confirm 안 분포: explore 4 · confirm 4

---

## 1. 지금 피처 선택에서 누수가 날 수 있는 곳

| # | 위치 | 종류 | 왜 문제인가 |
| ---: | --- | --- | --- |
| 1 | **피처 가설/풀 구성** (novel 90, locked5 동결) | soft / historical | 이 48개 배치를 보고 만든 후보·동결 목록. 외부 배치가 아니면 “사전등록”이 아님. |
| 2 | **Strict 게이트 explore 통계** (`select_strict_feature_shortlist.py`) | soft | \|d\|·permutation·FDR가 **같은 48의 explore(31)** 라벨에 의존. confirm을 안 써도 같은 배치 안 일반화 주장은 soft leakage. |
| 3 | **G4 bootstrap이 전체 48 리샘플** | hard-ish | 주석대로 stability가 **confirm 에피소드까지** 포함한 리샘플에서 계산됨 → 평가에 쓸 수 있는 샘플이 안정성 게이트에 들어감. |
| 4 | **Univariate LOO (전 48)** | diagnostic leakage | hard gate는 아니지만 리포트/감에 영향. |
| 5 | **Confirm / Test8로 숏리스트를 비교·채택** | peek | 여러 후보(locked5 / Strict5 / plus3)를 confirm·Test8 점수 보고 고르면 선택 누수. |
| 6 | **전역 top-\|d\| 후 같은 데이터 CV** (구 파이프라인) | hard | ~94% 과신의 원인. 현재 Strict는 이걸 피하려 explore-only 게이트를 씀. |

요약: Strict5는 confirm으로 **재랭킹하지 않지만**, (a) 같은 배치 explore로 고르고 (b) G4가 전 데이터 bootstrap이며 (c) 역사적 풀/동결이 이 배치에 맞춰져 있어 **soft leakage**가 남는다. Test8을 “외부”처럼 쓰려면 선택에서 **완전히 빼야** 한다.

```text
[풀/동결 설계] ──soft──► 48 전체 지식
        │
        ▼
 explore(31) 게이트 G1–G3,G5,G6 ── soft (같은 배치)
        │
 G4 bootstrap(전체 48) ── 여기가 특히 위험 (confirm/Test 섞임)
        │
        ▼
 Strict5 / plus3
        │
 confirm·Test8 점수로 “어떤 세트가 낫다” 고르면 ── peek
```

---

## 2. Test8을 빼고 다시 뽑으면?

설정:

- 선택 풀 = 나머지 **40** 에피소드만 (Test8 라벨·피처 통계 미사용).
- 게이트 ≈ Strict: physics allowlist, \|d\|≥0.55, BH-FDR q≤0.10, bootstrap stab≥0.35, corr prune, k≤5.
- **One-shot:** 40 전부 한 번 선별.
- **빈도:** 40 안에서 층화 65% 선택셋 × **40 seeds** (각 seed마다 perm/stab 재계산).

### 2.1 One-shot (40 전체)

| | 결과 |
| --- | --- |
| STRICT 통과 | **8**개 |
| 숏리스트 | `approach_track_err_std`, `carry_right_vy_mean`, `novel_lift_closure_slope`, `novel_post_release_omega_max`, **`cand_post_open_palm_speed`** |
| Orig Strict5 | 5개 **모두** 여전히 `pass_strict=True` |
| 차이 | 숏리스트에서 `novel_finger_sync_at_grasplift_mean` 대신 `cand_post_open_palm_speed` (G6 상관/점수 경쟁) |

Orig Strict5 게이트 (40 one-shot):

| Feature | \|d\| | q | stab | pass_strict |
| --- | ---: | ---: | ---: | --- |
| approach_track_err_std | 1.26 | 0.049 | 0.967 | yes |
| carry_right_vy_mean | 1.24 | 0.049 | 0.917 | yes |
| novel_post_release_omega_max | 1.28 | 0.049 | 0.600 | yes |
| novel_lift_closure_slope | 1.05 | 0.049 | 0.683 | yes |
| novel_finger_sync_at_grasplift_mean | 1.02 | 0.049 | 0.500 | yes |

### 2.1b Test Acc (누수 제외 선별 → Test8만 평가)

선택에 Test8을 **전혀 쓰지 않은** 피처로만 볼 때의 정확도:

| 설정 | Acc | Bal | Fail recall | 비고 |
| --- | ---: | ---: | ---: | --- |
| **One-shot shortlist → train 40 → Test8** | **0.875** | 0.875 | 0.75 | 누수 제외 선별의 primary |
| 40 seeds: select on 65% of 40, **train on that select**, Test8 | mean **0.819** ±0.123 | — | — | q05 0.625 · med 0.75 · max 1.0 |
| 40 seeds: same selected feats, **train on all 40**, Test8 | mean **0.850** ±0.107 | 0.850 | 0.844 | q05 0.625 · med 0.875 · max 1.0 |

참고(선택에 과거 누수가 있는 동결 셋 — 비교용):

| Feature set (train 40 → Test8) | Acc | Fail recall |
| --- | ---: | ---: |
| Orig Strict5 (역사적 soft leakage) | 1.000 | 1.00 |
| Locked5 | 0.750 | 0.75 |

→ **누수 제외로 고른 피처의 Test8 Acc는 one-shot 0.875, 반복 선택 평균 약 0.82–0.85.**  
Orig Strict5의 1.0은 이 holdout에서 높지만, 그 목록 자체는 Test8 제외 없이 예전에 뽑힌 것이라 “누수 없는 선별 Acc”로 치면 안 된다.

### 2.2 선택 빈도 (40 seeds × 65% of 40)

숏리스트끼리 평균 Jaccard ≈ **0.24** (셋이 자주 바뀜).  
Orig Strict5 5개 중 숏리스트에 평균 **2.35/5 (47%)** 만 포함.

| Feature | 숏리스트 빈도 | pass_strict 빈도 | pass_strong 빈도 | Strict5? |
| --- | ---: | ---: | ---: | --- |
| `approach_track_err_std` | **80%** (32/40) | 42.5% | 92.5% | yes |
| `carry_right_vy_mean` | **50%** | 27.5% | 62.5% | yes |
| `novel_lift_closure_slope` | **47.5%** | 22.5% | 60% | yes |
| `novel_post_release_omega_max` | **35%** | 22.5% | 52.5% | yes |
| `lift_closure_std` | 35% | 20% | 37.5% | locked |
| `novel_finger_sync_at_grasplift_mean` | **22.5%** | 17.5% | 27.5% | yes |
| `cand_post_open_palm_speed` | 20% | 17.5% | 22.5% | new |
| `novel_post_release_speed_max` | 17.5% | 22.5% | 35% | — |
| `approach_speed_maxabs` | 12.5% | 10% | 20% | locked |
| `cand_post_open_joint_speed` | 10% | 15% | 15% | — |
| `carry_right_vz_mean` | 10% | 2.5% | 20% | — |

티어: STRICT 20회 / STRONG 폴백 20회 (작은 선택셋에서 FDR·stab이 자주 비어 STRONG으로 내려감).

해석:

1. **가장 자주 다시 뽑히는 것:** `approach_track_err_std` (80%).  
2. **Strict5 코어 4개** (track_err, carry_vy, lift_slope, omega_max)는 숏리스트 **35–80%**.  
3. **`novel_finger_sync_at_grasplift_mean`** 는 Strict5 중 가장 불안정 (**22.5%** 숏리스트) — Test8 제외·서브샘플에서는 경쟁자(`cand_post_open_*`, `lift_closure_std`)에 밀림.  
4. 빈도 실험의 `pass_strict`가 숏리스트보다 낮은 이유: 작은 선택셋(≈26)에서 FDR/stab을 동시에 통과하기 어렵고, STRONG 폴백·G6가 최종 5개를 채움.

---

## 3. 실무 메시지

1. 누수의 핵심은 “confirm을 게이트에 넣었는가”보다 **같은 48 배치로 고르고 같은 배치로 자랑하는 soft leakage** + **G4 전수 bootstrap**.  
2. Test8을 빼도 Strict5 멤버는 one-shot에서 전원 STRICT 통과; 다만 반복 선택 시 **finger_sync만 빈도가 낮음 (22.5%)**.  
3. Test8 Acc 1.0(Orig Strict5)은 holdout 평가로 의미 있지만, 선택 빈도가 100%가 아니므로 “유일한 정답 셋”은 아님.  
4. 대외 주장용으로는 이 숏리스트를 **새 에피소드에 a priori**로 가져가거나, 최소 double-holdout/nested만 인용.

산출물: `oneshot_gate_diagnostics.csv`, `selection_frequency.csv`, `test8_scores.csv`, `summary.json`.
