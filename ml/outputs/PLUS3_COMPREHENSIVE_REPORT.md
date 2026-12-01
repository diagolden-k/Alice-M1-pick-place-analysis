# Plus3 종합 보고서: 피처 · 선택 · 검증 · 신뢰 범위

작성: 2026-12-01 (Asia/Seoul)  
대상: **locked5 + strict novel-3 (= plus3)**  
데이터: Alice M1 pick-and-place 에피소드 **N=48** (CSV/FK 기반 피처만)  
동결 정의: `ml/frozen_protocol/LOCKED_PLUS_STRICT3.json`

---

## 0. 한 줄 결론

Plus3는 **동결된 운동학 8피처 + balanced LogReg(C는 train에서만 튜닝)** 로 tip-over 관련 성공/실패를 가르는 후보 모델이다.  
**같은 48개 안**에서는 locked5보다 confirm / nested / .632에서 유리하고, 자유 피처 재선택·고의 악설정·외부 데이터 일반화 주장은 **믿으면 안 된다**.

| 인용해도 되는 핵심 수치 (프로토콜 LogReg, C 튜닝) | locked5 | plus3 |
| --- | ---: | ---: |
| Confirm Acc (explore에서 C만 튜닝 → confirm 1회) | 0.765 | **0.941** |
| Nested CV Acc | 0.875 | **0.896** |
| .632 Acc | 0.861 | **0.901** |
| LOO Acc | 0.896 | 0.896 |

---

## 0.5 처음 보는 사람을 위한 설명: 무엇을 했고, 어디서 속았고, 어떻게 걸렀는가

이 절만 읽어도 “프로젝트가 정확히 무엇을 했는지”와 “왜 처음의 94%를 믿으면 안 되는지”를 따라갈 수 있다.

### A. 문제 설정 (한 문장)

Alice M1 로봇이 병을 **집고 → 들고 → 옮기고 → 놓고 → 손을 떼는** 각 에피소드(총 48개)의 관절/손 궤적만 보고, 병이 tip-over 등으로 **실패할지**를 작은 분류기로 가리려 했다.

### B. 정확히 무엇을 했는가 (타임라인)

| 단계 | 한 일 | 산출의 성격 |
| --- | --- | --- |
| ① 원 파이프라인 | 수백 개 운동학 피처에서 **전체 데이터로** Cohen’s d 상위 피처를 고른 뒤 CV/SVM으로 성공·실패를 맞춤 | “정확도 ≈ **94%**”처럼 보임 |
| ② 누수 감사 | 같은 피처를 **fold마다 train만으로 다시 고르는** honest/nested CV로 재측정 | 94%가 **선택 누수**임을 확인 (honest ≈ **0.67–0.71**) |
| ③ Leakage-safe locked5 | explore(65%)에서만 피처·하이퍼를 정하고 **동결**, confirm(35%)은 **한 번만** 채점 | 공정 내부 상한: confirm ≈ **0.76–0.82** |
| ④ Novel 피처 90개 | CSV/FK로 손가락 동기·리프트 슬립·릴리스 각속도 등 **물리적으로 새 측정**을 추가 | 후보 풀 확대 (기존~299 + novel90 = 389) |
| ⑤ Strict multi-gate | explore에서만 효과·FDR·안정·물리·비중복 게이트 → novel **3개**만 통과 | add-on 후보 확정 |
| ⑥ Plus3 = locked5+3 | 피처 재선택 없이 LogReg로 confirm/LOO/nested/.632·설정·최악 검증 | 상대 이득 후보 (confirm **0.941** 등) |
| ⑦ 한계 명시 | 외부 새 배치 없이는 “배포 성능”을 닫지 않음 | soft leakage·N=48 잔존 |

직관: **①은 “답을 보고 시험 문제를 만든 뒤 같은 시험으로 채점”**에 가깝고, **③~⑥은 “시험지를 미리 잠근 뒤 채점”**에 가깝다.

### C. 과적합·leakage는 어디서 발견됐는가?

아래는 “의심”이 아니라 **수치가 무너지면서 드러난 지점**이다.

#### C1. Feature selection leakage (치명) — 원 94%의 본체

- **발견 위치:** 원 파이프라인 `run_pipeline.py`가 **전 에피소드 라벨로** top-k \|d\|를 고른 뒤, 그 고정 피처 위에서만 CV (`FINAL_VALIDATION_REPORT.md`).
- **증상:** Optimistic Acc/F1 ≈ **0.938 / 0.943**.
- **정체:** 평가 fold의 라벨 정보가 이미 피처 선택에 섞인 **selection-optimistic CV**. 일반화 성능이 아님.
- **반박 실험:** fold마다 train만으로 top-25 재선택 → Acc ≈ **0.71** (honest), nested ≈ **0.67**, honest LOO ≈ **0.69**.  
  → 선택 누수만으로 **약 20–27%p 하락**. fold 간 피처 Jaccard ≈ **0.26** (매번 다른 피처가 뽑힘).

#### C2. Quality-score 순환 평가 (높음)

- **발견 위치:** 품질점수 = 라벨 기반 가중치 + **같은 데이터에 fit한** \(P_{\text{success}}\) 블렌드 후, 다시 라벨과 상관.
- **증상:** corr(score, label) ≈ **0.90**.
- **반박:** OOF \(P\)로 바꾸면 ≈ **0.80**, 분류기 항 제거(base만) ≈ **0.74**.  
  → 0.90은 “검증된 품질”이 아니라 **자기상관에 가깝다**.

#### C3. In-sample 과적합 / 확률 뭉침 (중간)

- **발견 위치:** 전체 fit 후 `episode_results` 예측.
- **증상:** in-sample Acc ≈ **0.98**, 확률값이 극단(≈0.9 / ≈0.07)으로 몰림.
- **반박:** 공정 프로토콜 confirm/nested/.632는 **0.76–0.90대**로 내려감. 큰 \(C\), scaler 제거 시 confirm이 **0.65–0.71**까지 붕괴 (`plus3_settings_sweep`).

#### C4. 피처 복제·다중공선성으로 부풀린 “신호 개수” (중간)

- **발견 위치:** top-25 중 \|r\|>0.9 쌍 다수; `novel_finger_sync_mean`↔`rms` \|r\|≈**0.93**.
- **증상:** “25개 독립 피처”처럼 보이지만 PCA 90% 분산 ≈ **8차원**.
- **반박/조치:** 상관 프룬·메커니즘당 개수 제한·mean/rms 중복 탈락 (strict G6).

#### C5. “자유 재선택하면 또 94%처럼 보인다” — 같은 함정의 재현 (확인용)

- **발견 위치:** `plus3_remaining_stress` optimistic free select.
- **증상:** 전체 라벨로 고른 뒤 CV → Acc ≈ **0.92**.
- **반박:** 같은 규칙을 **nested(폴드 안 선택)** 하면 ≈ **0.79–0.81**. train 40% bakeoff에서 free ≈ **0.66–0.72** vs 동결 plus3 ≈ **0.87**.  
  → **낙관적 고점 ≠ 정직한 성능**. 동결이 이긴다.

#### C6. Plus3 자체에 남은 soft leakage (인정, 완전 반박 불가)

- Novel 3는 **이 48개의 explore 라벨**로 게이트를 통과했다.
- 따라서 이 데이터셋 안의 confirm 0.941은 “완전 무누수 외부 성능”이 **아니다**.  
  반박이 아니라 **범위 제한**: 외부 새 배치 a priori 평가 전까지 일반화 문장 금지.

### D. 위험 유형 → 반박/제한에 쓴 검증 (대응표)

| 위험 | 어디서 보였나 | 무엇을 했는가 (반박·제한) | 결과 한 줄 |
| --- | --- | --- | --- |
| Selection leakage | 전역 top-k 후 CV ≈94% | Honest/nested 재선택; explore/confirm 분리; 피처 **동결** | 94% → ~0.67–0.71; locked/plus는 고정셋만 평가 |
| 같은 함정 재발 | free select optimistic ≈0.92 | Nested free select; frozen vs free bakeoff | nested ~0.80; frozen plus 우세 |
| 하이퍼 과적합 | 큰 \(C\), 스케일 없음 | \(C\)는 **train에서만** 튜닝; 설정 스윕 | 프로토콜 준수 시 안정, 악설정 시 붕괴 |
| 모델 선택 낙관 | 여러 모델을 같은 OOF로 고름 | 다중 모델 헤드투헤드 + 프로토콜 LogReg 고정 권고 | plus 이득은 LogReg에서 가장 또렷, 트리계열 혼재 |
| 우연 피처 | N=48에서 \|d\|만으로 상위 | 라벨 퍼뮤테이션 + BH-FDR(물리가족); bootstrap 안정 | strict novel 3만 통과 |
| 중복 피처 | mean/rms 등 | \|r\| 프룬, 메커니즘 쿼터 | sync mean 탈락, VIF&lt;2.3 |
| 품질점수 순환 | corr≈0.90 | explore-only 가중 + confirm 상관; OOF \(P\) | 순환 점수 인용 금지 |
| Confirm 운 | 17개 한 방 | LOO, nested, .632, repeated, adversarial 200 | 중앙은 양호, 최악 꼬리(~0.65) 존재 |
| Soft leakage | novel을 이 데이터 explore로 고름 | 문서에 명시; **외부 배치** 요구 | 내부 상대비교만 허용 |
| 외부 일반화 | (데이터 없음) | **반박 불가** — 새 에피소드 필요 | 미검증 |

### E. “반박했다”의 정확한 의미

- **반박 성공:** “원 94% = 일반화 성능” 주장은 **기각**. selection leakage로 설명되고, honest 프로토콜에서 재현되지 않는다.
- **부분 반박:** plus3가 locked5보다 **같은 프로토콜·같은 48개 안**에서 낫다는 상대 비교는 여러 축(confirm/nested/.632/설정/자유선택 bakeoff)에서 지지된다.
- **반박 실패(=아직 열림):** “plus3 confirm 94%가 새 로봇/새 세션에서도 나온다”는 **검증 자체가 없음**. soft leakage + N=48 때문에 닫히지 않는다.

### F. 읽기 가이드 (한 장)

```text
원 보고서 94%  ──(selection leakage)──►  honest ~0.67–0.71
                                              │
                                              ▼
                                    locked5 동결 (confirm ~0.76–0.82)
                                              │
                                    novel 90 + strict gate
                                              ▼
                                    plus3 후보 (confirm 0.941 등)
                                              │
                         ┌────────────────────┼────────────────────┐
                         ▼                    ▼                    ▼
                   상대 이득 지지         soft leakage 잔존      외부 배치 필요
                 (여러 내부 검증)      (이 48개 explore 사용)   (일반화 문장 금지)
```

---

## 1. Plus3는 어떤 피처로 작동하는가?

### 1.1 구성 (8개)

| # | 피처 | 출처 | 메커니즘 | 물리적 역할 |
| ---: | --- | --- | --- | --- |
| 1 | `approach_track_err_std` | locked5 | approach_stability | 접근 중 손끝 궤적 흔들림 → 접촉/충돌 위험 |
| 2 | `approach_speed_maxabs` | locked5 | approach_aggressiveness | 접근 최고속도 → 충격·과도 진입 |
| 3 | `lift_closure_std` | locked5 | grasp_lift_closure_dynamics | 리프트 중 손 닫힘 변동 → 그립 불안정 |
| 4 | `carry_right_vy_mean` | locked5 | transport_lateral_motion | 운반 횡속도 → 플레이스 잔여 관성 |
| 5 | `prop_retreat_burst_speed` | locked5 | retreat_release_yank | 손 개방 직후 후퇴 속도 → 걸림/잡아채기 |
| 6 | `novel_finger_sync_at_grasplift_mean` | novel add-on | grasp_finger_asynchrony | grasp/lift 손가락 비동기 → 불균일 그립 |
| 7 | `novel_lift_closure_slope` | novel add-on | lift_grip_slip | 리프트 중 closure 기울기 → 슬립 |
| 8 | `novel_post_release_omega_max` | novel add-on | post_release_angular_yank | 릴리스 후 각속도 피크 → 요동/팁 충격 |

앞 5개 = **leakage_safe_v1 locked5** (기존 동결).  
뒤 3개 = **strict multi-gate를 통과한 novel add-on**.

### 1.2 모델이 피처를 쓰는 방식

1. 결측 → 중앙값 대체  
2. StandardScaler (권장; Robust도 OK, scaler 없음은 위험)  
3. Logistic Regression (`class_weight=balanced`, L2)  
4. Explore(또는 해당 fold train)에서만 `C ∈ {0.1,0.3,1,3,10}` 튜닝  
5. 임계값 기본 0.5  

부트스트랩 부호 안정성 (plus3, 200회): **8개 피처 모두 stable_sign=True**  
(접근 흔들림·횡속도는 음수 쪽, sync/slope/ω·일부 grip 항은 양수 쪽으로 자주 고정)

LOFO ablation (LOO Acc 기준): 빼면 가장 아픈 것은  
`approach_track_err_std` (−0.042) → `carry_right_vy_mean` / `novel_finger_sync_at_grasplift_mean` (−0.021).  
novel slope/ω는 LOO에서 단일 제거 시 0 변화(대체·상관으로 흡수)이나, confirm 이득·strict 게이트·부호 안정성에서 역할이 확인됨.

VIF: 전부 **&lt; 2.3** (다중공선성 경미). condition number ≈ 3.7.

---

## 2. 피처는 어떻게 선택되었고, 왜 통계적으로 타당한가?

### 2.1 전체 흐름

```text
기존 ~299 피처 뱅크
    + CSV/FK novel 90 (tilt/ω, regrasp, finger sync, lift slip, place impact, post-release)
        → 합집합 389
            → 라벨-블라인드 물리 allowlist (tip-over 메커니즘만)
            → explore-only 다중 게이트 (아래)
                → STRICT shortlist 5
                    → locked5는 유지 + novel 3만 add-on = plus3 (8)
```

### 2.2 Strict 게이트 (explore only; confirm은 평가 전용)

| Gate | 규칙 | 의미 |
| --- | --- | --- |
| G1 coverage | 유한값 ≥80%, 비자명 | 측정 가능 |
| G2 effect | explore \|Cohen’s d\| ≥ 0.55 | 효과 크기 |
| G3 not chance | 라벨 퍼뮤테이션 → BH-FDR **q≤0.10** (physics-ok 가족 안) | 우연 배제 |
| G4 stability | bootstrap 선택 빈도 ≥ 0.35 (80×) | 분할 안정 |
| G5 physics | tip-over/grasp-place allowlist | 메커니즘 |
| G6 nonredundant | \|r\|&lt;0.70 프룬, vs locked \|r\|&lt;0.80, 메커니즘당 ≤2 | 중복 제거 |

Funnel: 389 → physics-ok 149 → \|d\|≥0.55 중 FDR 통과 9 → STRICT 5 → (locked 유지 정책) plus3 = locked5 + novel3.

Novel 3의 explore 통계 요약:

| Feature | \|d\|exp | perm p | FDR q | stab freq | univ LOO |
| --- | ---: | ---: | ---: | ---: | ---: |
| `novel_finger_sync_at_grasplift_mean` | 1.33 | 0.0020 | 0.074 | 0.838 | 0.771 |
| `novel_post_release_omega_max` | 1.24 | 0.0005 | 0.074 | 0.763 | 0.708 |
| `novel_lift_closure_slope` | 1.07 | 0.0030 | 0.083 | 0.800 | 0.708 |

### 2.3 “통계적으로 타당하다”의 범위 (중요)

**타당한 점**

- 선택 통계는 **explore에만** 쓰고 confirm은 재랭킹하지 않음.  
- 물리 allowlist는 **라벨 비의존** → FDR 가족을 사전에 축소하는 정당성.  
- 효과·FDR·안정성·비중복·메커니즘을 **동시에** 요구 (단일 \|d\| 낚시 금지).  
- `finger_sync_mean` vs `rms`처럼 r≈0.93 중복은 탈락/정리.

**한계 (타당성의 경계)**

- Novel 3 선정에 explore 라벨이 들어갔으므로, 이 48개에 대한 soft leakage는 **인정**해야 함 (`LOCKED_PLUS_STRICT3.json` note).  
- 전 풀 389에 대한 full-pool FDR은 N≈31 explore에서 비어 있음 → “절대적 다중검정 통과”가 아니라 **사전 물리가족 안에서의 FDR**.  
- Locked5 중 3개(`approach_speed_maxabs`, `lift_closure_std`, `prop_retreat_burst_speed`)는 이번 STRICT를 **재통과하지 못함**. 역사적 동결 유지(soft leakage).  
- 최종 일반화 타당성은 **외부 에피소드 a priori confirm**에서만 닫힘.

---

## 3. 거친 검증 과정 전부 (열거)

아래는 신규 데이터 없이 수행한 검증이다. 상세 경로는 각 항목 끝 참고.

### A. 프로토콜·동결

1. Leakage-safe locked5 explore/confirm 프로토콜 (`leakage_safe_protocol/`)  
2. Locked5 extra stats: Wilson, permutation, .632, calibration 등 (`leakage_safe_extra_stats/`)  
3. In-distribution augmentation + aug-OK 검증 (`leakage_safe_augmentation/`, `augmentation_ok_validation/`)  
4. Locked feature physics + confirm FN 비디오 감사 (`feature_physics_failure_review.md`)

### B. Novel 피처 구축·중복 검증

5. Novel 90 추출 (CSV/FK) (`novel_physics_features/`)  
6. Novel 효과·기존뱅크 중복·locked add-on (`novel_physics_validation/`)  
7. 기존 299+novel 합집합 랭킹·nested/explore 선택 (`combined_feature_bank_validation/`)  
8. Strict multi-gate shortlist (`strict_feature_shortlist/`)

### C. Plus3 본검증

9. Locked5 vs plus3: confirm / LOO / repeated / perm / McNemar / Wilcoxon (`locked_plus_strict3_validation/`)  
10. Confirm 에피소드 교정: **33, 34 수정 / broken 0**

### D. 모델·데이터 변형

11. 다중 모델 (LogReg, LinearSVC, Ridge, RF, ExtraTrees, GBDT, KNN, NB) (`locked_plus_strict3_robustness/`)  
12. 랜덤 스플릿·train-size·feature noise·local-gauss aug·undersample  
13. Protocol-tuned LogReg 축 재확인

### E. 무추가데이터 전수 스위트

14. Nested CV, .632/.632+, optimism, multi-k CV, Brier/calibration (`plus3_no_new_data_suite/`)  
15. LOFO ablation, coef bootstrap 부호 안정성, VIF, learning curve  
16. Train label-noise, permutation importance, Bayes confirm posterior  
17. Validation checklist CSV

### F. 설정 민감도

18. C 그리드, C-튜닝 그리드×inner folds (`plus3_settings_sweep/`)  
19. class_weight, penalty/solver, scaler/imputer  
20. threshold (explore 선택 vs confirm diagnostic)  
21. split train_size×seeds, max_iter

### G. 잔여 스트레스 (요청 반영)

22. Train↓ Confirm↑ (confirm 35–65%) (`plus3_remaining_stress/`)  
23. 자유 피처 선택 optimistic vs nested-honest vs frozen  
24. 최악 꼬리(q05/min), adversarial confirm 200회, 쉬운 에피소드 제거 후 재분할  
25. 고의 악설정 콤보 (C=10, no scaler, no class_weight)

### H. 불가능한 검증 (명시)

26. **새 수집 배치 외부 confirm** — 데이터 추가 없이는 불가  
27. 실배포 드리프트 / 다른 로봇·물체 도메인 — 불가

---

## 4. 주요 수치 정리

### 4.1 본검증 (같은 explore/confirm 스플릿, 피처 재선택 없음)

| Metric | locked5 | plus3 | Δ |
| --- | ---: | ---: | ---: |
| Confirm Acc (C 튜닝 정식) | 0.765 | **0.941** | +0.176 |
| Confirm Bayes 평균 [95% CI] | 0.737 [0.52,0.90] | **0.895 [0.73,0.99]** | — |
| LOO Acc | 0.896 | 0.896 | 0 |
| Nested CV | 0.875 | **0.896** | +0.021 |
| .632 | 0.861 | **0.901** | +0.040 |
| Repeated holdout mean | ~0.867 | ~0.895 | +0.028 |
| Confirm fixed / broken | — | **2 / 0** (ep 33,34) | — |
| Repeated Wilcoxon (plus&gt;locked) | — | p≈**0.0017** | — |
| Confirm McNemar mid-p | — | 0.25 (불일치 2개뿐) | underpowered |

참고: C를 튜닝하지 않고 고정하면 confirm이 달라질 수 있음 (예: 양쪽 C=1이면 둘 다 0.824). **인용은 항상 “train에서 C 튜닝” 조건.**

### 4.2 설정 스윕

- 매칭 설정에서 weighted P(plus≥locked) ≈ **0.86**  
- 유지해야 할 설정: L2 + balanced + standard/robust + **C 튜닝** + thr 0.5  
- 깨지는 설정: 고정 C≥1, scaler 없음(confirm ~0.71), L1 penalty

### 4.3 다중 모델

- Protocol LogReg(C 튜닝): plus 이득  
- 대체 모델 confirm 승/무/패 ≈ **4/3/2** (RF·NB·SVC·C=0.1 상승 / Ridge·ExtraTrees 하락)  
- **트리/GBDT에 plus3 이득을 기대하면 안 됨**

### 4.4 Train↓ Confirm↑ / 자유선택 / 최악

| 실험 | 결과 요약 |
| --- | --- |
| train 35% / confirm 65% | plus mean **0.861** vs locked **0.822** (분산↑) |
| 자유선택 optimistic | CV ~**0.92** (누수 상한) |
| 자유선택 nested honest | ~**0.79–0.81**, Jaccard ~0.38–0.55 |
| train 40% bakeoff | free **0.66–0.72** vs frozen plus **0.865** |
| adversarial confirm 200× | plus 최악 **0.647**, 중앙 **0.882**, P(plus≥locked)=0.78 |

---

## 5. 무엇이 믿을 만하고, 무엇을 믿으면 안 되는가?

### 5.1 믿어도 되는 것 (조건부)

1. **같은 N=48 · 피처 동결 · LogReg balanced · C 튜닝** 조건에서 plus3가 locked5보다 confirm/nested/.632에서 유리하다는 **상대 비교**.  
2. 8피처가 tip-over 단계(접근·그립·운반·릴리스)에 **물리적으로 매핑**된다는 점.  
3. Novel 3가 explore에서 효과·FDR(물리가족)·부트스트랩 안정·비중복 게이트를 통과했다는 **선별 절차의 엄격성**.  
4. 스케일/ L2 / balanced를 지키면 설정 축에서 대체로 안정.  
5. 자유 재선택이 nested에서 무너지므로 **동결 전략이 맞다**는 교훈.  
6. Confirm FN(33,34)이 비디오상 “성공이지만 불안정” 유형과 맞다는 정성 감사.

### 5.2 믿으면 안 되는 것 / 인용 금지

1. **Confirm 94% = 앞으로의 일반화 성능** — 샘플 17개·동일 배치·soft leakage 존재.  
2. **초기의 전역 top-\|d\| ~94%** — selection leakage.  
3. **자유 피처 선택 optimistic 점수** — 누수 상한.  
4. **“통계적으로 완전 무누수”** 주장 — novel 선정에 explore 라벨 사용.  
5. **RF/트리/다른 모델로 바꿔도 plus3가 항상 이득** — 검증상 혼재.  
6. **C를 크게 고정·스케일 제거·L1** 상태의 성능.  
7. **최악 분할 0.65를 무시**하고 중앙값만 홍보.  
8. **외부 로봇/물체/세션**으로의 자동 전이.  
9. McNemar confirm p=0.25를 “차이 없음”으로 오해 — 불일치 셀이 2개뿐이라 **검정력 부족**.  
10. Full-pool FDR 비통과를 무시하고 “모든 다중검정을 통과”라고 말하는 것.

### 5.3 아직 닫히지 않은 것 (다음 필수)

- **새 에피소드 배치**에 plus3 피처를 **사전 등록(a priori)** 한 뒤 계수만 적합·1회 평가.  
- 그때 confirm/CI가 유지되는지 보고 비로소 “일반화 가능” 문장 허용.

---

## 6. Soft leakage를 막고 “자유 선택”을 할 때 (후속 분석)

상세: `ml/outputs/soft_leakage_free_selection/soft_leakage_free_selection_report.md`

| 결론 | 근거 |
| --- | --- |
| Soft leakage를 **select/tune/confirm 분리**로 막으면 자유 선택은 Acc≈0.59–0.67로 붕괴 | double-holdout |
| 같은 조건에서 **동결 plus3 ≈ 0.89**가 압도 | a priori 피처가 소표본에서 유리 |
| 부득이 자유 선택 시 | **physics allowlist + bootstrap stab + (univ) + nested만 보고**; `d_only` 금지 |
| 일관 선택의 실무 기준 | Jaccard≥0.35, opt−nested gap≤0.05, small-train q05≥0.60 |

→ N=48에서는 soft leakage 차단과 자유 선택을 동시에 만족하기 어렵고, **plus3 동결 + 외부 배치 a priori**가 주전략이다.

## 7. 실무 권고 (짧게)

1. 분석·리포트 기본 모델: **plus3 + LogReg L2 + balanced + StandardScaler + train-C 튜닝 + thr 0.5**.  
2. Locked5 정체성은 유지하되, 비교 테이블에 plus3를 **candidate add-on**으로 병기.  
3. 피처 재낚시 금지. 외부 데이터 오기 전 shortlist 변경 금지.  
4. 대외 수치 인용 시 반드시 조건 명시: *N=48, frozen features, explore-tuned C, soft leakage acknowledged*.

---

## 8. 산출물 지도

| 주제 | 경로 |
| --- | --- |
| 동결 정의 | `ml/frozen_protocol/LOCKED_PLUS_STRICT3.json`, `PROTOCOL.md` |
| Strict 선별 | `ml/outputs/strict_feature_shortlist/` |
| 본검증 | `ml/outputs/locked_plus_strict3_validation/` |
| 무추가 전수 스위트 | `ml/outputs/plus3_no_new_data_suite/` |
| 설정 스윕 | `ml/outputs/plus3_settings_sweep/` |
| 모델·데이터 강건성 | `ml/outputs/locked_plus_strict3_robustness/` |
| Train↓/자유선택/최악 | `ml/outputs/plus3_remaining_stress/` |
| Soft-leakage–safe free select | `ml/outputs/soft_leakage_free_selection/` |
| 쉬운 말 요약 | `ml/outputs/FINAL_PLAIN_LANGUAGE_REPORT.md` |
| **본 종합본** | `ml/outputs/PLUS3_COMPREHENSIVE_REPORT.md` |

---

*이 보고서는 위 산출물의 수치를 취합한 것이며, 새로운 피처 선택이나 confirm 재피싱을 포함하지 않는다.*
