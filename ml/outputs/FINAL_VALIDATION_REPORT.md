# Final Validation Report — Overfitting & Suspicious Results

대상: `ml/outputs/ml_pipeline_report.md` (원 파이프라인)  
재현/교차확인: `ml/validate_generalization.py`, 후속 honest/TVT/similarity 실험, 독립 재계산(본 리포트)

**한줄 결론:** 성공/실패 신호는 존재하지만, 원 보고서의 **OOF F1≈0.94 / Acc≈0.94는 feature-selection leakage로 과대평가**다. 공정한 기대치는 대략 **Acc ≈ 0.65–0.85** (프로토콜·피처 풀에 따라)이며, **외부 holdout 없이는 deploy-ready로 보기 어렵다.**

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

## 3. 과적합인가? — 판정

| 질문 | 답 |
| --- | --- |
| 원 94%가 과대평가인가? | **예** (selection leakage가 핵심) |
| 신호가 전혀 없는 순수 과적합인가? | **아니요** (permutation p≪0.05, domain 고정 피처에서도 >majority) |
| 공정 CV 기대치는? | Honest top-25: **~0.65–0.71** / 사전 지정 physics·stable 피처: **~0.81–0.88** |
| 배포 가능 수준인가? | **아직 아님** — 외부/신규 에피소드 holdout 필요 |

### 보조 근거

1. **Learning curve:** 소표본에서 train≈1.0, val 갭 큼; N↑에 따라 갭↓ (전형적 소표본 과적합 양상).
2. **Similarity split:** 비슷한 episode끼리 학습하면 Acc↑, **dissimilar group**에서는 fixed17≈0.65 / honest≈0.63으로 급락 → 분포 이동에 취약.
3. **Subset stability:** 데이터 절반만 써도 shortlist Jaccard≈0.52 → 선택 자체가 샘플에 민감.
4. **TVT audit:** stable-9를 전 데이터로 고른 뒤 TVT하면 soft leakage ≈ **+0.12** (train-only reselect 대비).

---

## 4. “그래도 쓸 만한” 신호

완전 폐기할 수준은 아니다.

- Majority baseline ≈ **0.56**
- 고정 domain-10 / physics-17 / stable-9는 **사전 지정**에 가깝게 쓰면 Acc≈**0.81–0.88** (여전히 내부 CV)
- 반복적으로 살아남는 피처 후보:  
  `approach_track_err_std`, `approach_speed_maxabs`, `carry_right_vy_mean`, `carry_right_vz_mean`, `lift_duration` (+ lift_closure / retreat burst 계열)
- 단변량 LOO 최고도 `carry_right_vy_mean`≈0.75 수준 → 단일 피처만으로도 약한 분리 가능

권장 운영 가정: **“약한–중간 운동학 신호 + 큰 추정 불확실성”**, 원 보고서 94%는 인용하지 말 것.

---

## 5. 권장 조치

1. **피처 선택·모델 선택을 모두 fold 안(nested)에서** 수행한 수치만 1차 지표로 사용.
2. Quality score는 **라벨로 만든 가중치/확률을 같은 셋에서 상관 검증하지 말 것**; 새 에피소드 또는 temporal/session split으로만 검증.
3. top-|d| 25개 대신 **사전 지정 physics pool + 상관/패밀리 중복 제거** (또는 안정 피처 9개)를 기본으로.
4. `episode_results`의 pred/P_success는 **OOF 또는 held-out**로 교체해 문서화.
5. FDR·효과크기·선택 안정도를 보고서에 병기; “유의한 피처 0개 @ FDR0.05”를 숨기지 말 것.
6. 신규 demo/test 에피소드 **외부 holdout** 전에는 성능 숫자를 확정하지 말 것.

---

## 6. Verdict

```
signal_present_but_reported_metrics_overfit_optimistic
```

- **의심할 점: 있음** — 특히 전역 top-25 누수, quality corr 순환, in-sample episode 표, 약한 군집.
- **과적합: “선택/평가 낙관” 형태의 과적합이 명확** — 모델이 노이즈만 외운 수준은 아니나, **보고된 94%/0.90 corr는 신뢰할 수 없음.**
- 실무 기대: 같은 셋업의 새 에피소드에서 **대략 70% 전후(정직한 선택 시)** 또는 **피처를 사전 고정하면 80%대** 가능성. 확정은 외부 데이터로만.
