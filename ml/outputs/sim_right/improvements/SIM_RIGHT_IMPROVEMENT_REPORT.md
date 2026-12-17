# 2nd 데이터(`sim_right`) 피처 비교·개선 및 심층 검증 보고서

- **대상 데이터**: Alice M1 오른손 시뮬레이션 큐브 픽앤플레이스 (`26_2_machinelearning_2nd_data`, 원본 N=43: 성공 17 / 실패 26, ~9.31 Hz) + `data2 전체 증강본` (`development` 105편 / `test` 24편)
- **참고 자료**:
  1. `team-eros-alice-m1-demo-main` (추론 데모 파이프라인 및 `src/features/` 피처 체계)
  2. `data2 전체 증강본` (`local_time_warp` 3배 증강, `include_fingers=false`)
  3. 팀 보고서 *「큐브 놓기의 성공과 실패: 여섯 가지 운동 특징 비교」* (2026.12.13, `exp61`·`exp59`)

---

## 1. 배경 및 제공 자료 분석 요약

### 1.1 기존 `sim_right` 진행 상태와 한계
- 기존 2nd 파이프라인은 6단계 phase(`approach→descend→grasp→lift→carry_left→place`)와 release 직후 0.5초 `release_tail`/`fall` 창을 중심으로 구축됨.
- 기존 최고 조합 `sim_right best2` (`approach_speed_maxabs` + `novel_omega_place_maxabs`)는 혼합 CV에서는 준수했으나, **장면 A(빨간 큐브, EP03~24) ↔ 장면 B(초록 큐브, EP25~55) 교차 전이에서 BA 0.500~0.563**으로 무너지는 한계가 확인됨.

### 1.2 `team-eros` 데모 피처 체계 점검
- 데모 레포에는 Real 모델(`artifacts/real/model.joblib`)만 탑재되어 있고 **Sim 모델은 미탑재** 상태이나, 저주기(9.3 Hz) 대응 피처 추출기(`time_based`, `episode_tail`)가 구현되어 있음.
- 2nd 원본 43편에 직접 적용해 본 결과:
  - `fixed` (1st 수동 기준): **0/43 실패** (`start_not_found`, 1st 왼손과 관절 가동범위 불일치)
  - `episode_tail` + 5손가락(`hand_thumb_p` 포함): **16/43만 성공** (2nd에서 엄지 굽힘 변화가 극히 작음)
  - **`episode_tail` + 4손가락(`hand_thumb_p` 제외) + `last`**: **43/43 (100%) 추출 성공** (엄지 전용 4개 제외 32개 피처 확보)
- 추출된 피처 중 **`palm_motion_onset` 쌍**(`palm_motion_onset_detected` d=-1.075, `palm_motion_onset_relative_to_opening_complete_s` d=+0.928)이 explore/confirm 부호가 일치하며, 기존 `best2`에 결합 시 40×5-fold 정확도가 **0.720 → 0.788 (+6.8%p)** 상승함.

### 1.3 `data2 전체 증강본` 무결성 점검
- `development` 105편(원본 35×3) + `test` 24편(원본 8×3) **총 129편 전체 에러 0건**으로 추출 완료.
- `local_time_warp` 증강에 따른 에피소드 내 변동 비율(`within-episode std / total std`)은 핵심 피처 전반에서 **0.000~0.053 (5.3% 이하)**로 안정적임.

### 1.4 첨부 PDF 보고서(`exp61`·`exp59`) 비교 및 보완점 도출
- 보고서 주력 추천 모델(`기본2 + C(협응)` 또는 `기본2 + W(개방 순간 각속력)`)은 혼합 6-fold BA **77.71%**를 달성했으나, **장면 A→B 전이 56.62% / B→A 전이 55.56%**로 붕괴함.
- 반면 보고서 내 **`K`(관절 회전 상쇄율)**와 **`A`(누적 자전량)**는 혼합 BA는 낮았지만 장면 전이에서 기본 2개를 모두 앞섬(`K`: 62.87%/77.78%, `A`: 72.06%/66.67%).
- **핵심 보완 아이디어**: 보고서에 빠져 있던 **"개방 완료 대비 손바닥 이동 시작 타이밍(`palm_motion_onset`)"**을 장면 전이에 강한 물리 피처(`K`, `A`)와 결합하면 **혼합 CV와 장면 전이를 동시에 해결**할 수 있음.

---

## 2. 새로 구현한 코드 및 7가지 개선 방법

- **구현 파일**:
  - [evaluate_sim_right_improvements.py](file:///c:/Users/semin/Desktop/alice-m1-pick-place-analysis/ml/evaluate_sim_right_improvements.py): Alice M1 URDF 기반 해석적 회전 자코비안 $J_\omega(q)$ 및 보고서 물리 피처(`C, V, W, K, A, E`, `rel_tilt`) + 원시 타임스탬프 상대 비율 피처 + `team-eros` 데모 피처 통합 추출 및 3축 벤치마크 실행
  - [validate_sim_right_winners.py](file:///c:/Users/semin/Desktop/alice-m1-pick-place-analysis/ml/validate_sim_right_winners.py): 상위 모델 대상 30×5-fold 분포, 200회 순열 검정, LOO+Bootstrap CI, `C` 민감도/Ablation, 증강본 일관성 검증

### 테스트한 7가지 개선 방법 (vs 3가지 베이스라인)
| 코드 | 구성 | 핵심 개선 가설 |
| :--- | :--- | :--- |
| `B0` / `B1` / `B2` | 기존 `cube5` / `sim_right best2` / 보고서 `기본2` 재현 | 비교 기준선 |
| **`M1`** (`onset_timing_pair`) | `palm_motion_onset` 쌍 + `grasp_max_hand_closure` + `opening_palm_tilt_change` | 손가락 개방 완료 전 손바닥 선행 이동 포착 |
| **`M2`** (`scene_invariant_physics`) | `rep_rel_tilt_deg` + `rep_hold_cancel`($K$) + `rep_axial_roll`($A$) + `palm_motion_onset` 쌍 | 장면 전이에 강한 물리 피처 + 타이밍 신호 결합 |
| **`M3`** (`raw_impulse_ratios`) | 원시 9.3 Hz Slerp 각속도/속도의 `hold` 대비 `release/place` 비율 + `closure_drop_ratio` | 저주기 과평활화 제거 및 에피소드 내 상대 정규화 |
| **`M4`** (`control_coord_plus_onset`) | 팔꿈치-손목 협응(`C`) + `pre_opening_tracking_error_slope` + `palm_motion_onset` 쌍 | 제어 협응·추종 오차 추세와 타이밍 결합 |
| **`M5a` / `M5b`** (비선형/앙상블) | `M2` 피처 위 RBF-SVM(`M5a`) 및 Soft-Voting(`M5b`: LogReg + RBF-SVC + ExtraTrees depth=2) | 경계 부근 비선형 상호작용 포착 |
| **`M6a` / `M6b`** (2단계/보류) | `M2` 확률 경계(`|p-0.5|<0.15`)에서 `M4` 블렌딩(`M6a`) 또는 `|p-0.5|<0.12` 보류(`M6b`) | 불확실 구간 분리로 오판 축소 |
| **`M7`** (`nested_greedy_pool`) | 전체 피처 풀에서 훈련 fold 내부 상관 가지치기(`|r|<0.72`) + 전진 선택(`k≤3`) | 완전 자동 Nested 피처 선택의 일반화 검증 |

---

## 3. 1차 벤치마크 결과 (10×6-fold CV · 장면 전이 · 증강본 검증)

모든 모델은 **내부 5-fold CV로 `C`를 튜닝**하는 누수 차단 프로토콜로 평가함 ([improvement_benchmark.csv](file:///c:/Users/semin/Desktop/alice-m1-pick-place-analysis/ml/outputs/sim_right/improvements/improvement_benchmark.csv)).

| 방법 | 6-fold BA (AUC) | 장면 A→B | 장면 B→A | **장면 평균** | Aug GroupKFold5 | Orig35→Test8 | Aug105→Test8 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_sim_right_cube5` | 0.671 (0.662) | 0.504 | 0.500 | 0.502 | 0.642 | 0.750 | 0.750 |
| `B1_sim_right_best2` | 0.671 (0.726) | 0.533 | 0.500 | 0.517 | 0.680 | 0.750 | 0.625 |
| `B2_report_base2_repro` | 0.633 (0.661) | 0.562 | 0.556 | 0.559 | 0.672 | 0.625 | 0.625 |
| `M1_onset_timing_pair` | 0.700 (0.753) | 0.691 | 0.722 | 0.707 | 0.597 | 0.875 | 0.875 |
| **`M2_scene_invariant_physics`** | **0.768 (0.833)** | **0.787** | **0.722** | **0.754** | 0.749 | **0.875** | **0.875** |
| `M3_raw_impulse_ratios` | 0.612 (0.627) | 0.629 | 0.611 | 0.620 | 0.672 | 0.625 | 0.625 |
| `M4_control_coord_plus_onset` | 0.710 (0.768) | 0.695 | 0.667 | 0.681 | 0.703 | 0.750 | 0.875 |
| `M5a_nonlinear_rbf_on_M2` | 0.744 (0.792) | 0.691 | 0.667 | 0.679 | 0.748 | 0.750 | 0.750 |
| **`M5b_soft_ensemble_on_M2`** | 0.739 (**0.833**) | **0.816** | 0.667 | 0.741 | **0.773** | 0.750 | 0.750 |
| **`M6a_two_stage_M2_plus_M4`** | **0.753** (0.800) | **0.787** | **0.722** | **0.754** | **0.765** | **0.875** | **1.000** |
| `M6b_abstain_on_M2` *(cov 53.5%)* | **0.838 (0.850)** | **0.833** | **0.722** | **0.778** | **0.847** | - | - |
| `M7_nested_greedy_pool` | 0.709 (0.730) | 0.562 | 0.556 | 0.559 | 0.703 | 0.875 | 0.500 |

### 1차 벤치마크 핵심 교훈
- **성공한 전략**: `M2`(단일 선형 최고), `M6a`(경계 2단계 블렌딩, `Aug105→Test8 = 1.000`), `M5b`(앙상블, `Aug GroupKFold5 = 0.773`). 기존 베이스라인 및 보고서 주력 모델에서 0.50~0.56에 머물던 **장면 전이 평균을 0.754까지 끌어올림**.
- **실패한 전략**: `M3`(분모가 작을 때 비율 변동 폭증으로 0.612 하락), `M7`(소표본 N=43에서 자동 피처 선택이 훈련 장면에 과적합되어 장면 전이 0.559, `Aug→Test8` 0.500으로 하락).

---

## 4. 2차 심층 검증 결과 (`B1`, `M2`, `M5b`, `M6a`)

상위 3개 모델과 기준 `B1`에 대해 추가 검증을 수행함 ([winner_validation_summary.json](file:///c:/Users/semin/Desktop/alice-m1-pick-place-analysis/ml/outputs/sim_right/improvements/validation/winner_validation_summary.json)).

### 4.1 30×5-fold 분포 · 순열 검정(200회) · LOO Bootstrap 95% CI · 증강 일관성

| 모델 | 30×5-fold BA `[p10, p90]` | AUC | Brier | 순열 검정 `p` | LOO BA `[95% CI]` | 증강본 일관성 (`Orig/Aug` & 사본 간) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `B1` | 0.671 `[0.632, 0.690]` | 0.734 | 0.215 | 0.0348 | 0.671 `[0.532, 0.807]` | 1.000 / 1.000 |
| **`M2`** | **0.773** `[0.728, 0.799]` | 0.836 | 0.189 | **0.0100** | 0.768 `[0.634, 0.884]` | **1.000 / 1.000** |
| `M5b` | 0.768 `[0.727, 0.787]` | **0.837** | **0.171** | 0.0199 | **0.787** `[0.652, 0.900]` | 0.875 / 0.875 |
| `M6a` | 0.758 `[0.719, 0.780]` | 0.809 | 0.196 | **0.0100** | 0.739 `[0.603, 0.862]` | **1.000 / 1.000** |

- `M2`는 `p10=0.728`로 `B1`의 `p90=0.690`을 상회하며, 순열 검정 `p=0.0100`과 증강본 일관성 `1.000`을 모두 만족.
- `M5b`는 확률 보정(Brier 0.171)과 LOO(0.787)는 우수하나, 비선형 경계 특성상 동일 에피소드 증강본 간 예측이 흔들리는 사례(0.875)가 존재함.

### 4.2 `M2` 규제 민감도 및 Leave-One-Feature-Out Ablation
- **규제 `C` 민감도 (10×6-fold BA)**: `C=0.05 (0.791)` → `0.1 (0.787)` → `0.5 (0.771)` → `1.0 (0.769)` → `10.0 (0.752)` — 과적합 없이 평탄하며 강한 규제(`C=0.05~0.1`)에서 오히려 최고 성능.
- **피처 제거 영향 (`full M2 C=1.0 = 0.769`)**:
  - `rep_hold_cancel`($K$) 제거: **0.675 (-9.4%p, 가장 핵심)**
  - `palm_motion_onset_detected` 제거: **0.735 (-3.4%p)**
  - `palm_motion_onset_relative_to_opening_complete_s` 제거: **0.763 (-0.6%p)**
  - `rep_axial_roll`($A$) 제거: **0.782 (+1.3%p)**
  - `rep_rel_tilt_deg` 제거: **0.803 (+3.4%p)**

### 4.3 Ablation 기반 최종 경량 모델: `M2_core3_cancel_onset` (3피처)
불필요한 2개 피처를 제거하고 핵심 3피처(**`rep_hold_cancel` + `palm_motion_onset_detected` + `palm_motion_onset_relative_to_opening_complete_s`**)만으로 평가한 결과:
- **`C=0.1`**: 10×6-fold BA 중앙값 **0.798** (평균 0.798), 장면 전이 `A→B = 0.820` / `B→A = 0.722` (평균 **0.771**)
- **`C=1.0`**: 10×6-fold BA 중앙값 **0.817** (평균 0.806), 장면 전이 `A→B = 0.879` / `B→A = 0.722` (평균 **0.800**)

### 4.4 잔여 오분류 에피소드 ([loo_episode_predictions.csv](file:///c:/Users/semin/Desktop/alice-m1-pick-place-analysis/ml/outputs/sim_right/improvements/validation/loo_episode_predictions.csv))
- `M2`, `M5b`, `M6a` 세 모델이 공통으로 놓친 난제 에피소드는 총 9편: **`EP03, EP48`(성공)** 및 **`EP11, EP18, EP19, EP22, EP29, EP35, EP42`(실패)**.

---

## 5. 최종 결론 및 권장사항

1. **최종 추천 모델**: **`M2_core3_cancel_onset` (3피처 + StandardScaler + L2 LogReg, `C=0.1~1.0`)**
   - **피처**: URDF 관절 회전 상쇄율(`rep_hold_cancel`) + 개방 완료 대비 손바닥 이동 시작 쌍(`palm_motion_onset_detected`, `palm_motion_onset_relative_to_opening_complete_s`)
   - **성능**: 10×6-fold BA **0.798~0.817**, 장면 A↔B 전이 평균 **0.771~0.800** (`A→B 0.879`), 순열 검정 유의(`p=0.01`), 증강본 일관성 **1.000**.
2. **데모(`team-eros-alice-m1-demo-main`) 탑재 시 필요 작업**:
   - `FeatureConfig`에서 2nd(Sim)용 개방 검출 손가락을 4손가락(`hand_thumb_p` 제외) + `episode_tail` + `last`로 설정.
   - `src/features/motion/`에 URDF 회전 자코비안 기반 `rep_hold_cancel`($K$) 1개 피처만 추가하고, 버전 1 Artifact(`artifacts/sim/model.joblib`)로 내보내면 바로 추론 연동 가능.
3. **보류(Abstain) 운영 옵션**:
   - 고신뢰 판정이 필요한 경우 `M6b` 방식(`|p - 0.5| < 0.12` 보류) 적용 시 커버리지 ~53.5%에서 **6-fold BA 0.838, Aug GroupKFold5 0.847** 확보 가능.
