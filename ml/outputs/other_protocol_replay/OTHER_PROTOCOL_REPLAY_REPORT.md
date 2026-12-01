# 상대(alice-action-project) 조건 재실행 · 교차 비교

작성: 2026-12-01 (Asia/Seoul)  
상대 소스: `alice-action-project-main.zip`  
데이터: 본 저장소 `26_2_machinelearning_1st_data` (success 27 / fail 21)  
주의: 상대 `metadata.json`의 CSV SHA-256과 본 저장소 CSV 해시가 **전원 불일치**. 에피소드 ID·라벨 구성은 동일하나 파일 바이트가 다름(개행/저장 형식 또는 미세 수치 차이 가능).

---

## 0. 문서 정확도는 맞나? (결론)

**맞다.** 문서의 82.5% / 85.0%는 **고정 Test가 아니라 Development 40의 5-fold OOF**이며, 아래 설정을 그대로 쓰면 **비트 단위로 같은 혼동행렬까지 재현**된다.

근거 문서: `docs/analysis/feature_evaluation_status.md`

> 아래 정확도는 Development 40개(실패 17개, 성공 23개)의 OOF 기준입니다.

| 문서 주장 | 재현 (동일 혼동행렬) |
| --- | --- |
| 기준5 RBF SVM **82.5%**, 실패 12/17, 성공 오경보 2/23 | Acc **0.825**, CM `[[12,5],[2,21]]` |
| 기준5 3-NN **77.5%**, 실패 12, 성공 FP 4 | Acc **0.775**, CM `[[12,5],[4,19]]` |
| 기준5+progress 3-NN **85.0%**, 실패 12 유지, 성공 FP 4→1 | Acc **0.850**, CM `[[12,5],[1,22]]` |
| 기준5+progress RBF **75.0%** (하락) | Acc **0.750**, CM `[[10,7],[3,20]]` |

초기 재실행이 문서보다 ~10%p 낮았던 이유: `experiment.example.json` 기본값 `post_velocity_group="wrist"`를 그대로 썼기 때문. 문서는 **「개방 중 팔 추종 오차 MAE」** → `post_velocity_group="arm"`이 필수.

고정 Test 8은 문서에 최종 점수로 주장되지 않았고, 같은 설정으로 돌리면 **0.50–0.625**로 떨어진다 (`docs/batch_cv_usage.md`: 고정 Test는 이미 평가했고 후속 비교는 Dev CV로 기록).

---

## 1. 상대가 한 방식 (문서·코드 재구성)

| 항목 | 설정 |
| --- | --- |
| 분할 | 고정 Test **8** (성공4/실패4) + Development **40** (성공23/실패17), seed=42 |
| 보고 지표 | Dev **5-fold OOF accuracy** (fold 합친 40개 예측) |
| 피처 초점 | 손가락 **개방(손 펴기)** 전·중·후 이벤트 |
| 개방 판정 | start 0.1 / complete 0.9 / hold 0.1s, 수동 closed/open (Dev episode 1 캘리브) |
| 손/소스 | left / `state` |
| 윈도 | `pre_opening_window_seconds=2`, `post_opening_window_seconds=1` |
| **추종 오차 부위** | `post_velocity_group="arm"` (**팔**, example 기본 wrist와 다름) |
| 전처리 | StandardScaler → 분류기 |
| 기준5 | `pre_opening_arm_speed`, `pre_opening_mean_finger_speed`, `tracking_error_mae`, `post_opening_wrist_speed`, `post_opening_arm_speed` |
| 최고 조합 | 기준5 + 손가락별 `opening_mean_finger_progress_rate__{index,middle,pinky,ring,thumb_p}` → **3-NN** |
| 모델 하이퍼 | RBF SVM `C=1, gamma=scale, class_weight=None` / KNN `n_neighbors=3` |
| 증강 | 비교표 기준 비활성 |
| Test 취급 | 한 번 평가 후 **선택·비교에서 제외**, Dev CV만 계속 기록 |

Test 에피소드: `10, 15, 18, 26, 30, 34, 47, 48`.

절차 요약:

1. Dev episode 1로 손가락 closed/open 수동 캘리브  
2. 개방 이벤트 기준 특징 정의·배치 CV (`batch-cv`)로 후보 탐색  
3. “기준5”를 앵커로 후보를 붙였다 뺐다 하며 **Dev OOF**만 비교  
4. 고정 Test는 이미 봤다고 명시하고 후속 보고에서 빼 둠

---

## 2. 재실행 결과 (상대 파이프라인, 문서 정합)

실행: Python 3.12.3, 상대 requirements, 기존 `data/splits/*` 재사용.  
핵심 스위치: `feature_config.post_velocity_group = "arm"`, windows `2.0 / 1.0`.

### 2.1 Development OOF (문서와 일치)

| 설정 | 모델 | Dev OOF Acc | Fail recall | 성공 FP | 문서 |
| --- | --- | ---: | ---: | ---: | --- |
| 기준5 (arm, 2s/1s) | RBF SVM C=1 | **0.825** | 0.706 (12/17) | 2/23 | **0.825** ✓ |
| 기준5 (arm, 2s/1s) | 3-NN | **0.775** | 0.706 (12/17) | 4/23 | **0.775** ✓ |
| 기준5+progress5 (arm, 2s/1s) | 3-NN | **0.850** | 0.706 (12/17) | 1/23 | **0.850** ✓ |
| 기준5+progress5 (arm, 2s/1s) | RBF SVM | **0.750** | 0.588 (10/17) | 3/23 | **0.750** ✓ |
| 기준5 (wrist 잘못, 2s/1s) | RBF SVM | 0.725 | 0.529 | — | (오설정; 초기 재실행) |
| `post_opening_arm_speed` 단독 (0.5/0.5) | LDA | 0.675 | 0.471 | — | 0.675 ✓ |

### 2.2 고정 Test 8 (Dev 40 fit → 1회; 문서 비주장)

| 설정 | 모델 | Test Acc | Fail recall |
| --- | --- | ---: | ---: |
| 기준5 (arm, 2s/1s) | RBF SVM | **0.625** | 0.25 |
| 기준5 (arm, 2s/1s) | 3-NN | **0.625** | 0.25 |
| 기준5+progress | 3-NN | **0.500** | **0.00** |
| 기준5+progress | RBF SVM | **0.500** | **0.00** |

**해석:** 문서 숫자는 Dev OOF로서 정직하게 재현된다. 다만 그 숫자로 고른 최고 조합은 같은 파이프라인의 고정 Test에서 크게 내려가, Dev 선택 낙관이 크다.

원 지표: `their_pipeline_metrics.json` (arm 정합 run 포함).

---

## 3. 세민 피처를 상대 분할에 올려 교차 채점

동일 Dev folds / Test 8. 모델: LogReg L2 + balanced + StandardScaler, C는 train(또는 Dev)에서만 그리드.

| 피처셋 | Dev OOF Acc | Test Acc | Fail recall (Test) |
| --- | ---: | ---: | ---: |
| locked5 | **0.900** | **0.750** (6/8) | 0.75 |
| strict5 (게이트 재선택 5) | **0.875** | **1.000** (8/8) | 1.00 |
| plus3 (8) | **0.875** | **0.875** (7/8) | 0.75 |

원 결과: `our_features_on_their_split.json`.

주의:

- 세민 피처는 과거 이 48개 분석에서 나온 shortlist라 soft leakage가 남음.
- Test n=8에서 Acc 1.0은 **과신 금지**.
- 같은 분할에서 상대 개방 피처 Test(0.50–0.625)보다 세민 tip-over 피처가 높게 나옴.

---

## 4. 세민 쪽에 “비슷한 조건”으로 테스트하는 방법

목표: 상대와 같이 **(A) 고정 홀드아웃 8 + (B) Dev만으로 선택/튜닝 + (C) Test는 1회**.

### 4.1 최소 레시피

1. **분할 고정** — Test `10,15,18,26,30,34,47,48` (또는 상대 split CSV 그대로).
2. **피처 동결** — 세민 shortlist 또는 상대 기준5(+progress); `tracking_error`는 **arm**.
3. **Dev만** — 5-fold OOF로만 비교·튜닝. Test로 피처 고르지 않음.
4. **Test 1회** — Dev 40 fit → Test 8. Acc / fail-recall / CI 병기.
5. **보고** — Primary=Test once, Secondary=Dev OOF. “Dev 최고 OOF”는 선택 로그일 뿐 최종 주장 아님.

### 4.2 공정 비교 체크리스트

- [ ] 같은 48 에피소드·같은 Test ID  
- [ ] `post_velocity_group=arm`, windows 2/1 (상대 기준5 재현 시)  
- [ ] 피처 집합 사전 고정  
- [ ] Dev OOF와 Test를 표에 나란히  
- [ ] n_test=8 한계 명시  
- [ ] CSV 해시 불일치 시 “완전 재현”이 아니라 “동일 ID 재실행”으로 표기

---

## 5. 결론

1. 상대 문서 **82.5% / 85%는 Dev OOF로 정확**하며, **팔 추종 오차 + pre/post 2s/1s**로 혼동행렬까지 재현된다.  
2. 그 숫자는 **홀드아웃 Test 성능이 아니다**. 같은 설정 Test8은 **0.50–0.625**.  
3. 세민 tip-over shortlist를 같은 분할에 올리면 Dev OOF 0.875–0.90, Test 0.75–1.00 (n=8·soft leakage 주의).  
4. 공정 비교는 “Dev에서 고른 뒤 Test 1회” 프로토콜을 양쪽에 동일 적용하는 것.

---

*상대 zip에는 원본 `outputs/`가 없어, 문서 + 공개 코드·설정으로 재구성해 재실행했다. example.json 기본 `post_velocity_group=wrist`와 문서의 「팔 추종 오차」가 어긋나 초기 재실행이 빗나갔고, arm으로 고치면 문서와 일치한다.*
