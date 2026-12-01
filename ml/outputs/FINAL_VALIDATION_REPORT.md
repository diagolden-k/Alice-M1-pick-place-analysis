# Final Validation Report — Overfitting & Suspicious Results

대상: `ml/outputs/ml_pipeline_report.md` (원 파이프라인)  
재현/교차확인: `ml/validate_generalization.py`, 후속 honest/TVT/similarity 실험, 독립 재계산(본 리포트)

**한줄 결론:** 성공/실패 신호는 존재하지만, 원 보고서의 **OOF F1≈0.94 / Acc≈0.94는 feature-selection leakage로 과대평가**다.  
고정 피처셋 공정 검증에서는 **stable9 ≈ 0.90, fixed17 ≈ 0.87 (TVT LogReg)** 수준이고, pool40 통째 사용은 더 약하다. **외부 holdout 없이는 deploy-ready로 보기 어렵다.**

---

## 1. 원 보고서가 주장한 수치

| 항목 | 보고값 | 비고 |
| --- | --- | --- |
| Classifier | SVM-RBF, C=3, γ=scale | Stratified 5-fold OOF |
| OOF F1 / Acc | **0.943 / 0.938** | top-25 \|Cohen's d\| 사용 |
| Clustering | GMM k=4 | sil=0.137, ARI=0.257 |
| Quality score ↔ label | **corr=0.897** | 75% effect-size 항 + 25% P_success |

데이터: **N=48** (success 27 / fail 21), 후보 피처 **267개** → top-25 선택.

---

## 2. 의심 포인트 (우선순위)

### 2.1 [치명] Feature selection leakage — 원 94%의 주원인

원 파이프라인(`ml/run_pipeline.py`)은 **전체 48개 에피소드에서 Cohen's d를 구한 뒤** top-25를 고정하고, 그 위에서만 CV를 돌린다.

```56:65:ml/run_pipeline.py
def load_xy(top_k: int = TOP_K_FEATURES):
    feat = pd.read_csv(FEAT)
    rank = pd.read_csv(RANK)
    cols = rank["feature"].head(top_k).tolist()
    ...
```

| 프로토콜 | Acc | F1 |
| --- | ---: | ---: |
| Optimistic (원 파이프라인과 동일: 전역 top-25) | **0.938** | **0.943** |
| Honest (fold마다 train만으로 top-25 재선택) | **0.708** | **0.750** |
| Honest LOO | **0.688** | 0.717 |
| 독립 재계산 nested (fold내 선택+그리드) | **0.667** | **0.724** |

→ 선택 누수만으로 **약 20–27%p** 하락. 보고된 94%는 **일반화 성능이 아니라 selection-optimistic CV**.

피처 선택 안정도(fold간 Jaccard) ≈ **0.26**, fold 공통 피처는 3개뿐  
(`approach_track_err_std`, `approach_joint_speed_std`, `carry_right_vy_mean`).

### 2.2 [높음] 다중검정 후 유의한 피처가 거의 없음

`feature_influence_report.md` 기준:

- FDR 0.05에서 유의한 피처: **0개**
- FDR 0.10에서: **2개**
- 1위 `approach_track_err_std` FDR ≈ **0.054**

효과크기(|d|≈0.7–1.3)는 커 보이지만 N=48에서는 **우연으로도 top-|d|가 크게 잡힐 수 있다.**  
다만 permutation(honest) p≈0.01 → **완전 노이즈는 아님**.

### 2.3 [높음] Quality metric 순환 평가

공식: `score = 100 * (0.75 * Σ w_i u_i + 0.25 * P_success)`

- `w_i`, 방향(invert) ← **라벨 기반 Cohen's d**
- `P_success` ← **같은 데이터에 fit한 분류기 in-sample 확률**
- 평가: 같은 라벨과 상관

| 구성 | corr(score, label) |
| --- | ---: |
| 보고서 (in-sample P 블렌드) | **0.897** |
| OOF P로 블렌드 (독립 재계산) | **0.796** |
| base만 (분류기 제외) | **0.737** |

→ 0.897은 **목표가 아닌 자기상관에 가깝다.** 품질점수의 “검증 상관”으로 쓰면 안 된다.

### 2.4 [중간] `episode_results.csv`는 OOF가 아님

`best_est.fit(X,y)` 후 `predict`/`predict_proba`를 전체에 적용.

- In-sample Acc ≈ **0.979** (오분류 1건: episode 2)
- 보고서 OOF Acc ≈ **0.938**
- 표의 `P_success`가 ≈0.905 / ≈0.072에 **몰림** → 확률 보정 약함, 해석용 신뢰도 낮음

### 2.5 [중간] 피처 다중공선성 / 유효 차원

top-25 중 \|r\|>0.9 쌍 **14개** (같은 phase의 mean/rms/maxabs 복제).  
PCA로 분산 90% ≈ **8차원**, 95% ≈ **11차원**.  
→ “25개 독립 신호”가 아니라 **소수의 운동학 패턴 + 복제 통계**.

### 2.6 [중간] Clustering 해석 과신

- Silhouette **0.137** → 군집 경계가 약함
- 선택 점수에 ARI(라벨 정렬)를 넣음 → 순수 unsupervised가 아님
- 이름(`CleanSuccess_*` / `Fail_*`)은 success_rate로 붙인 사후 라벨

### 2.7 [낮–중] 모델 선택 다중성

7모델 × 다수 하이퍼파라미터를 **같은 48샘플 OOF로 고름** → nested 없이 모델 선택 낙관 편향 추가.  
동일 top-25에서의 nested(하이퍼만) Acc≈0.875는 optimistic보다 낮고 honest보다 높음.

---

## 3. fixed17 / pool40 / stable9 — 공정 검증 (optimistic 제외)

스크립트: `ml/validate_feature_sets.py`  
산출물: `ml/outputs/feature_set_validation/`

### 3.1 피처셋 정의

| 셋 | n | 사용법 |
| --- | ---: | --- |
| **fixed17** | 17 | physics-17 전부 고정 (fold 재선택 없음) |
| **pool40_fixed** | 40 | physics-40 전부 고정 |
| **pool40_honest15** | ≤15 | pool40에서 **train fold만** top-|d| + \|r\|&lt;0.70 prune |
| **stable9** | 9 | subset-stability min_freq≥0.6 고정 리스트 |

Caveat: **stable9 리스트 자체**는 전체 48 에피소드 subset-stability로 골랐으므로 mild **soft leakage**. fixed17/pool40은 큐레이션된 사전 풀로 취급(fold 선택 누수는 없음).

### 3.2 검증 절차 (모든 셋 동일)

1. Stratified **5-fold OOF** (fold 안 validation으로 C 선택)
2. **LOO** OOF
3. Repeated **TVT 60/20/20 × 40** (C는 validation만; test는 최종 1회)
4. **Permutation** null (5-fold Acc, n=200)
5. **Dissimilar GroupKFold** (standardized pool40에서 KMeans k=4 → group split)

Majority baseline ≈ **0.5625**. 모델: LogReg / SVM-RBF.

### 3.3 결과 (LogReg 중심)

| feature_set | 5-fold Acc | LOO Acc | TVT test Acc | TVT std | train−test gap | Dissimilar Acc | perm p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **stable9** | 0.896 | **0.896** | **0.908** | 0.089 | **0.023** | **0.896** | 0.005 |
| **fixed17** | **0.938** | 0.875 | 0.870 | 0.097 | 0.065 | 0.750 | 0.005 |
| **pool40_honest15** | 0.917 | 0.833 | 0.798 | 0.169 | 0.151 | 0.750 | 0.005 |
| **pool40_fixed** | 0.833 | 0.812 | 0.785 | 0.133 | 0.176 | 0.792 | 0.005 |

SVM-RBF는 전 셋에서 LogReg보다 대체로 낮고 (TVT: stable9 0.85 / fixed17 0.82 / pool40≈0.78), train−test gap도 더 큼.

### 3.4 해석

1. **stable9가 가장 안정적** — LOO·TVT·dissimilar가 모두 ~0.90 근처, gap≈0.02. 다만 soft leakage를 감안하면 **실제 신규 데이터에서는 약간 낮아질 여지**.
2. **fixed17은 강하지만 분포 이동에 취약** — 5-fold 0.94는 좋아 보이나 dissimilar group에서 **0.75**로 하락. “비슷한 에피소드” CV 낙관 가능.
3. **pool40_fixed는 N=48 대비 과다 차원** — TVT·gap이 최악 쪽 (Acc≈0.79, gap≈0.18). 40개를 통째로 쓰면 이득보다 분산/과적합 비용이 큼.
4. **pool40_honest15** — 5-fold는 높지만 (0.92) TVT·LOO·분산이 흔들림 (TVT std 0.17, Jaccard≈0.61). 풀을 후보로 쓰는 공정법은 맞지만, **고정 소형 셋(stable9/fixed17)보다 불안정**.
5. 네 셋 모두 permutation p≈0.005 → **majority/chance 대비 실신호**.

### 3.5 실무 추천 (이 데이터 한정)

1. 기본 모델: **LogReg + stable9 또는 fixed17** (SVM-RBF 비권장).
2. pool40은 **전부 쓰지 말고**, 필요 시 honest 선택용 후보 풀로만.
3. 보고 숫자: optimistic 94% 대신 **TVT mean±std / LOO / dissimilar**를 함께 제시.
4. stable9를 인용할 때는 soft leakage 한 줄 명시.

상세 표·그림: `ml/outputs/feature_set_validation/feature_set_validation_report.md`

### 3.6 stable9 추가 검증 (새 데이터 없이)

스크립트: `ml/validate_stable9_extra.py` → `ml/outputs/stable9_extra_validation/`

새 에피소드가 없을 때 쓸 수 있는 압박 테스트와 결과:

| 방법 | 목적 | 결과 |
| --- | --- | --- |
| **Nested stability** | 리스트 soft leakage 제거 (train에서만 “stable” 재선택) | Fixed 5-fold **0.875** → nested **0.729** (Δ≈**0.15**); LOO 0.896→**0.750** |
| **Bootstrap .632 / .632+** | Apparent Acc 낙관 보정 | Apparent 0.938 → .632/**.632+ ≈ 0.877** |
| **LOFO** | 피처 의존성 | `lift_closure_std` 제거 시 LOO −0.083; `approach_track_err_std` −0.062 |
| **Adversarial dissimilar split** | 분포 이동 스트레스 | random 0.867 vs adversarial **0.852** (min 0.67) — 큰 붕괴는 없음 |
| **Feature noise** | 측정 노이즈 내성 | σ×0.5 → 0.82; σ×1.0 → **0.75**; σ×1.5 → 0.68 |
| **Bootstrap vote 안정성** | 예측 흔들림 | mean agreement **0.91**, ≥0.8인 에피소드 77%, OOB maj Acc 0.90 |
| **Episode-order split** | 시간/세션 대리 분할 | early→late 0.92; late→early **0.79** (성공률 분포도 다름) |

**판정:** `stable9_signal_present_but_optimistic_list`

- 고정 stable9 숫자(~0.88–0.90)는 **리스트를 전체 48로 고른 soft leakage**를 포함.
- 같은 안정선택 절차를 fold 안에서만 하면 **~0.73–0.75**가 더 정직한 하한에 가깝다.
- 그래도 majority(0.56)·permutation·adversarial·.632 모두에서 신호는 유지 → **폐기할 수준은 아님**.
- 실무 인용: 고정 리스트 Acc를 쓰려면 soft leakage를 명시하거나, **nested 재선택 수치(~0.75)** 를 보수 보고.

### 3.7 Tiny sets (k=3..5)

스크립트: `ml/validate_tiny_feature_sets.py` → `ml/outputs/tiny_feature_sets/`

stable9를 3~5개로 줄여 LogReg로 동일 계열 검증.

#### Fixed curated (사전 지정 shortlist)

| set | k | 5-fold | LOO | TVT mean±std | perm p |
| --- | ---: | ---: | ---: | ---: | ---: |
| k3_uni_core | 3 | 0.792 | 0.771 | 0.783±0.116 | 0.010 |
| k3_lofo | 3 | 0.833 | 0.812 | 0.743±0.128 | 0.010 |
| k3_phase_cover | 3 | 0.771 | 0.750 | 0.770±0.119 | 0.010 |
| **k4_uni_lofo** | 4 | **0.875** | 0.812 | **0.860±0.111** | 0.010 |
| k4_approach_carry_tilt | 4 | 0.833 | 0.833 | 0.803±0.130 | 0.010 |
| **k5_stable_top** | 5 | **0.875** | **0.896** | **0.893±0.103** | 0.010 |
| k5_kinematics | 5 | 0.792 | 0.750 | 0.783±0.116 | 0.010 |
| stable9 (ref) | 9 | 0.875 | 0.896 | 0.900±0.089 | 0.010 |

`k5_stable_top` = `carry_right_vy_mean`, `approach_speed_maxabs`, `approach_track_err_std`, `lift_closure_std`, `prop_retreat_burst_speed`  
→ **9개와 LOO/TVT가 거의 동일** (4개 피처 제거해도 손실 거의 없음).

#### Nested honest (train에서만 부분집합/top-k 선택)

| protocol | k | 5-fold Acc | notes |
| --- | ---: | ---: | --- |
| nested best-subset (stable9) | 3 | **0.729** | LOO-outer는 **0.604** (선택 불안정) |
| nested best-subset (stable9) | 4 | **0.854** | |
| nested best-subset (stable9) | 5 | **0.854** | fold 공통: approach_speed/track + lift_closure |
| nested top-\|d\| (pool40) | 3–5 | 0.63–0.67 | pool에서 즉석 top-k는 tiny에서 약함 |

#### 해석 / 추천

1. **k=5 (`k5_stable_top`)**: stable9 성능을 유지하는 최소 실용 셋. 1순위 고정 shortlist.
2. **k=4 (`k4_uni_lofo`)**: TVT 0.86으로 준수, LOO 0.81 — 조금 더 공격적 축소.
3. **k=3**: fixed도 ~0.75–0.81, nested는 **0.60–0.73** → 과도한 축소. 해석용 프로토타입만.
4. 전체 데이터에서 LOO로 고른 enum best(k4 LOO 0.917)는 **선택 낙관** — 인용 시 nested 0.85와 함께.

### 3.8 k4 / k5 추가 검증 (stable9과 동일 스위트)

스크립트: `ml/validate_k4_k5_extra.py` → `ml/outputs/k4_k5_extra_validation/`

| metric | k4_uni_lofo | k5_stable_top | stable9 |
| --- | ---: | ---: | ---: |
| Fixed 5-fold | 0.875 | 0.875 | 0.875 |
| Fixed LOO | 0.812 | **0.896** | 0.896 |
| Nested stability 5-fold | 0.688 | 0.708 | **0.729** |
| Nested stability LOO | 0.604 | 0.604 | **0.750** |
| Soft Δ (fixed−stab) 5-fold | 0.188 | 0.167 | **0.146** |
| Apparent / .632 | 0.896 / 0.842 | 0.917 / **0.870** | 0.938 / 0.877 |
| Adversarial / random | 0.810 / 0.850 | **0.854** / 0.892 | 0.852 / 0.867 |
| Noise σ×1.0 | **0.742** | 0.717 | 0.750 |
| Vote agree / OOB | 0.929 / 0.833 | **0.941** / **0.896** | 0.909 / 0.896 |
| early→late / late→early | 0.833 / **0.875** | 0.833 / 0.792 | 0.917 / 0.792 |

LOFO 요약:
- **k4**: `approach_track_err_std`, `lift_closure_std` 제거 시 LOO −0.042
- **k5**: `lift_closure_std` −0.104, `prop_retreat_burst_speed` −0.083

**판정:** 둘 다 `*_signal_present_but_shortlist_optimistic`

- 고정 shortlist 숫자는 soft leakage를 포함 (k4 Δ≈0.19, k5 Δ≈0.17 @5-fold).
- **k5가 k4보다 전반적으로 우세** (.632, adversarial, fixed LOO, OOB).
- nested stability LOO는 k4/k5 모두 **~0.60**으로 보수 하한이 낮음 — 새 데이터 없이 “5개면 끝”이라고 확정하긴 이름.
- 실무: 고정 보고는 **k5 + .632≈0.87** 를 쓰고, 보수 구간은 nested **~0.70 (5-fold) / ~0.60 (LOO)**.

### 3.9 k=6..8 추가 + 최종 피처 수 확정

스크립트: `ml/validate_final_feature_count.py` → `ml/outputs/final_feature_count/`

`grow_from_k5` 체인으로 k=5→9를 같은 stress 지표로 비교.  
점수 = `0.35·LOO + 0.25·TVT + 0.25·.632 + 0.15·adv − 0.15·softΔ`, 최고점 ±0.015 안에서는 **더 작은 k** 선택.

#### grow_from_k5 / stable9 stress

| set | k | LOO | TVT | .632 | Adv | Nested stab | Soft Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **k5_grow** | **5** | **0.896** | 0.893 | 0.870 | **0.854** | 0.708 | 0.167 |
| k6_grow | 6 | 0.896 | **0.907** | 0.867 | 0.819 | 0.708 | 0.188 |
| k7_grow | 7 | 0.896 | 0.893 | **0.877** | **0.865** | 0.708 | 0.188 |
| k8_grow | 8 | 0.875 | 0.897 | 0.869 | 0.846 | 0.729 | **0.125** |
| stable9 | 9 | 0.896 | 0.900 | 0.877 | 0.852 | 0.729 | 0.146 |

Nested best-subset(CV5)는 k=4..8에서 모두 **≈0.854**, k=9에서 0.875 — 피처를 더 넣어도 honest 성능은 거의 평탄.

#### 최종 확정

- **맞출 개수: 5개**
- **피처 목록 (`k5_stable_top` / `k5_grow_from_k5`):**
  1. `carry_right_vy_mean`
  2. `approach_speed_maxabs`
  3. `approach_track_err_std`
  4. `lift_closure_std`
  5. `prop_retreat_burst_speed`
- **이유:** k6~8·9를 넣어도 LOO/.632가 유의미하게 안 오르고, k6는 TVT만 살짝 오른 대신 adversarial이 하락. 동점권에서 최소 k 선택.
- **차점:** k7 (+ `prop_tilt_pitch_release`, `carry_right_track_err_std`) — 점수 거의 동일, 여유 있으면 해석용으로 추가 가능.
- **비권장:** k=3~4(성능↓), k=8(LOO↓), 피처 수를 9로 늘리는 것(이득≈0).

### 3.10 stable9 9피처 통계적 유의성

스크립트: `ml/analyze_stable9_significance.py` → `ml/outputs/stable9_significance/`

success(n=27) vs fail(n=21). Welch / Mann–Whitney / permutation + **BH-FDR·Holm (m=9)**.

| feature | Cohen's d | Welch p | Welch FDR | MW FDR | FDR 유의 |
| --- | ---: | ---: | ---: | ---: | --- |
| approach_track_err_std | -1.285 | 0.0002 | 0.0018 | 0.0021 | Yes |
| carry_right_vy_mean | -1.037 | 0.0006 | 0.0027 | 0.0044 | Yes |
| prop_retreat_burst_speed | +0.902 | 0.0018 | 0.0055 | 0.0044 | Yes |
| lift_duration | -0.856 | 0.0068 | 0.0109 | 0.0080 | Yes |
| carry_right_vz_mean | +0.850 | 0.0102 | 0.0127 | 0.0057 | Yes |
| carry_right_track_err_std | +0.849 | 0.0037 | 0.0083 | 0.0044 | Yes |
| approach_speed_maxabs | -0.824 | 0.0153 | 0.0153 | 0.0075 | Yes |
| prop_tilt_pitch_release | +0.777 | 0.0113 | 0.0127 | 0.0159 | Yes |
| lift_closure_std | +0.772 | 0.0073 | 0.0109 | 0.0159 | Yes |

- **m=9 family 안에서는 9/9가 FDR·Holm 모두 α=0.05에서 유의.**
- 다만 피처가 같은 48개로 고른 shortlist라 p는 **낙관적**; 전체 ~267 피처 FDR에서는 예전에 0개(@0.05)였음.
- 효과크기 |d|≈0.77–1.28 (medium–large).

### 3.11 pool40 (m=40)에서 다시 보정하면

스크립트: `ml/analyze_pool40_significance.py` → `ml/outputs/pool40_significance/`

후보 pool을 **40개**로 두고 BH-FDR / Holm 적용.

| 기준 | pool40 전체 | stable9 생존 | k5 생존 |
| --- | ---: | --- | --- |
| Welch raw p<.05 | 24/40 | 9/9 | 5/5 |
| **Welch FDR m=40** | **23/40** | **9/9 전부** | **5/5 전부** |
| Welch Holm m=40 | 3/40 | **2/9** (`approach_track_err_std`, `carry_right_vy_mean`) | **2/5** (동일 2개) |
| MW FDR m=40 | 26/40 | 9/9 | 5/5 |

- **FDR(m=40)**: stable9·k5 모두 유의하게 남음 (다만 FDR 값이 m=9때보다 커짐).
- **Holm(m=40)**: 훨씬 보수적 → 사실상 **2개만** 강건 (`approach_track_err_std`, `carry_right_vy_mean`).
- 해석: pool40을 후보군으로 인정하면 FDR 기준으로는 shortlist가 버팀. “강한 확증”은 Holm 통과 2개에 가깝다.

---

## 4. 과적합인가? — 판정

| 질문 | 답 |
| --- | --- |
| 원 94%가 과대평가인가? | **예** (selection leakage가 핵심) |
| 신호가 전혀 없는 순수 과적합인가? | **아니요** (permutation p≪0.05; fixed17/stable9도 >majority) |
| 공정 CV 기대치 (풀 재선택) | Honest top-25 full pool: **~0.65–0.71** |
| 공정 CV 기대치 (고정 physics/stable) | fixed17/TVT **~0.87**; stable9 고정 **~0.88–0.90**이지만 nested 재선택 시 **~0.73–0.75** |
| 배포 가능 수준인가? | **아직 아님** — 외부/신규 에피소드 holdout 필요 |

### 보조 근거

1. **Learning curve:** 소표본에서 train≈1.0, val 갭 큼; N↑에 따라 갭↓ (전형적 소표본 과적합 양상).
2. **Dissimilar / similarity split:** fixed17은 mixed CV에서 높고 dissimilar에서 **~0.75**로 하락 → 스타일 다른 episode에 취약.
3. **Subset stability:** 데이터 절반만 써도 shortlist Jaccard≈0.52 → 선택 자체가 샘플에 민감.
4. **TVT audit:** stable-9를 전 데이터로 고른 뒤 TVT하면 soft leakage ≈ **+0.12** (train-only reselect 대비).

---

## 5. “그래도 쓸 만한” 신호

완전 폐기할 수준은 아니다.

- Majority baseline ≈ **0.56**
- **stable9 / fixed17** LogReg는 공정 프로토콜에서도 대체로 **0.85–0.91**
- 반복적으로 살아남는 피처 후보:  
  `approach_track_err_std`, `approach_speed_maxabs`, `carry_right_vy_mean`, `carry_right_vz_mean`, `lift_duration` (+ lift_closure / retreat burst 계열)
- 단변량 LOO 최고도 `carry_right_vy_mean`≈0.75 수준 → 단일 피처만으로도 약한 분리 가능

권장 운영 가정: **“중간 운동학 신호 + 프로토콜·분포에 따른 큰 분산”**, 원 보고서 optimistic 94%는 인용하지 말 것.

---

## 6. 권장 조치

1. **피처 선택·모델 선택을 모두 fold 안(nested)에서** 수행한 수치만 1차 지표로 사용 (또는 사전 고정 셋 + TVT/LOO).
2. Quality score는 **라벨로 만든 가중치/확률을 같은 셋에서 상관 검증하지 말 것**.
3. **최종 피처: 5개 (`k5_stable_top`)**. k6~8은 이득 미미. k=3 비권장. fixed17은 대안. pool40은 후보 풀만.
4. `episode_results`의 pred/P_success는 **OOF 또는 held-out**로 교체.
5. FDR·효과크기·선택 안정도·dissimilar Acc를 보고서에 병기.
6. 신규 demo/test 에피소드 **외부 holdout** 전에는 성능 숫자를 확정하지 말 것.

---

## 7. Verdict

```
signal_present_but_reported_metrics_overfit_optimistic
fixed_physics_sets_ok_internally_but_no_external_holdout
```

- **Optimistic 94%:** 신뢰 불가 (selection leakage).
- **fixed17 / stable9:** 내부 공정 검증에서 **실신호**; stable9 고정 리스트는 높아 보이지만 nested 재선택 시 **~0.75**로 내려 soft leakage가 확인됨. fixed17은 dissimilar에서 약화.
- **pool40:** 통째로 쓰면 손해; honest15도 fixed 소형 셋보다 불안정.
- 외부 holdout 전에는 deploy-ready로 보지 말 것.
