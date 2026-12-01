# 상대(alice-action-project) 조건 재실행 · 교차 비교

작성: 2026-12-01 (Asia/Seoul)  
상대 소스: `alice-action-project-main.zip`  
데이터: 본 저장소 `26_2_machinelearning_1st_data` (success 27 / fail 21)  
주의: 상대 `metadata.json`의 CSV SHA-256과 본 저장소 CSV 해시가 **전원 불일치**. 에피소드 ID·라벨 구성은 동일하나 파일 바이트가 다름(개행/저장 형식 또는 미세 수치 차이 가능).

---

## 1. 상대 조건 요약

| 항목 | 설정 |
| --- | --- |
| 분할 | 고정 Test **8** (성공4/실패4) + Development **40** (성공23/실패17), seed=42 |
| Dev 평가 | 5-fold OOF (fold당 Train 32 / Valid 8) |
| 피처 초점 | 손가락 **개방(손 펴기)** 전·중·후 이벤트 |
| 개방 판정 | start 0.1 / complete 0.9 / hold 0.1s, 수동 closed/open (Dev episode 1 캘리브) |
| 기본 손/소스 | left / `state` |
| 전처리 | StandardScaler → 분류기 |
| 문서상 기준5 | `pre_opening_arm_speed`, `pre_opening_mean_finger_speed`, `tracking_error_mae`, `post_opening_wrist_speed`, `post_opening_arm_speed` |
| 문서상 최고 | 기준5 + 손가락별 `opening_mean_finger_progress_rate__*` (5) → **3-NN Dev OOF 85%** |
| 문서상 기준5 RBF | Dev OOF **82.5%** |
| 증강 | 비활성 (재실행) |

Test 에피소드: `10, 15, 18, 26, 30, 34, 47, 48`.

---

## 2. 재실행 결과 (상대 파이프라인)

실행 환경: Python 3.12.3, 상대 `requirements.txt` 핀, 기존 `data/splits/*` 재사용.

### 2.1 Development OOF

| 설정 | 모델 | Dev OOF Acc | Fail recall | 문서 주장 |
| --- | --- | ---: | ---: | --- |
| 기준5 (window 2s/1s) | RBF SVM C=1 | **0.725** | 0.529 | 0.825 |
| 기준5 (window 0.5s/0.5s) | RBF SVM C=1 | **0.775** | 0.706 | (미기재) |
| 기준5 | 3-NN | **0.725** | 0.647 | ~0.775 |
| 기준5 | LogReg balanced C=1 | **0.675** | 0.706 | — |
| 기준5+진행속도5 (10) | 3-NN | **0.825** | 0.706 | **0.850** |
| 기준5+진행속도5 (10) | RBF SVM | **0.775** | 0.529 | 0.750 (문서: 추가 시 하락) |
| `post_opening_arm_speed` 단독 (0.5/0.5) | LDA | **0.675** | 0.471 | 0.675 |

### 2.2 고정 Test 8 (Dev 전체로 학습 후 1회)

| 설정 | 모델 | Test Acc | Fail recall | 비고 |
| --- | --- | ---: | ---: | --- |
| 기준5 (2s/1s) | RBF SVM | **0.625** (5/8) | 0.25 | 실패 1/4만 탐지 |
| 기준5+진행속도 | 3-NN | **0.500** (4/8) | **0.00** | 전부 성공 예측 |
| 기준5 | LogReg bal | **0.500** (4/8) | 0.25 | |

**해석:** Dev OOF에서 좋아 보이던 최고 조합(10피처 3-NN)이 Test에서 붕괴. n=8이라 구간이 넓지만, “Dev에서 고른 조합 ≠ 홀드아웃 성능”이 그대로 드러남.

원 지표 JSON: `their_pipeline_metrics.json`.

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
- Test n=8에서 Acc 1.0은 **과신 금지** (한 번의 작은 홀드아웃).
- 그래도 **같은 분할**에서 상대 개방 피처 Test(0.50–0.625)보다 세민 tip-over 피처가 높게 나옴.

---

## 4. 세민 쪽에 “비슷한 조건”으로 테스트하는 방법

목표: 상대와 같이 **(A) 고정 홀드아웃 8 + (B) Dev만으로 선택/튜닝 + (C) Test는 1회**.

### 4.1 최소 레시피 (추천)

1. **분할 고정**  
   - 상대 `data/splits/test.csv` / `development.csv` / `fold_*/` 를 그대로 쓰거나,  
   - 같은 seed=42·클래스별 Test 4개 규칙으로 재생성.  
   - 에피소드 ID: Test `10,15,18,26,30,34,47,48`.

2. **피처 동결**  
   - 후보 A: 세민 `strict5` 또는 `locked5` / `plus3` (이미 동결 정의 있음).  
   - 후보 B: 상대 기준5·기준5+진행속도 (개방 이벤트 피처를 세민 파이프에 이식하거나 상대 코드로만 추출).

3. **Dev만 사용**  
   - 5-fold OOF로 C(또는 모델)만 튜닝.  
   - 피처 재낚시·Test 점수 비교로 선택 금지.

4. **Test 1회**  
   - Dev 40 전체로 계수 fit → Test 8 채점.  
   - Acc / fail-recall / Wilson CI(또는 bootstrap) 병기.

5. **보고 형식**  
   - Primary = Test Acc (once).  
   - Secondary = Dev OOF.  
   - “Dev에서 여러 조합을 본 뒤의 최고 OOF”는 선택용이지 최종 주장 아님.

### 4.2 본 저장소에서 바로 할 일

```text
1) data/splits 를 ml/outputs/other_protocol_replay/ 아래에 복사해 고정
2) validate script:
   - load episode features (locked/strict/plus3)
   - load their fold CSVs
   - OOF on folds + one-shot Test
3) (선택) 상대 개방 피처 CSV를 export해 같은 splitter로 나란히 채점
```

이미 교차 채점 결과는 이 폴더의 JSON에 있음. 스크립트화하면 반복 가능.

### 4.3 공정 비교 체크리스트

- [ ] 같은 48 에피소드·같은 Test ID  
- [ ] 같은 전처리(스케일·결측)  
- [ ] 피처 집합은 사전에 고정 (Test 보고 고르지 않음)  
- [ ] Dev OOF와 Test를 표에 나란히  
- [ ] n_test=8 한계 명시  
- [ ] CSV 바이트/해시가 다르면 “완전 재현”이 아니라 “동일 ID 재실행”으로 표기

---

## 5. 결론

1. 상대 조건으로 **실행 가능**했고, 문서 최고 조합(10피처 3-NN)은 Dev OOF **0.825**(문서 0.85에 근접).  
2. 같은 조합의 **고정 Test는 0.50**으로 떨어져, Dev 선택 낙관이 큼.  
3. 세민 tip-over shortlist를 **같은 분할**에 올리면 Dev OOF 0.875–0.90, Test 0.75–1.00.  
4. 세민 쪽 다음 스텝은 “상대식 고정 Test 프로토콜”을 공식 채점 경로로 두고, 개방 피처 vs tip-over 피처를 **동결 후 1회 Test**로만 비교하는 것.

---

*이 문서는 상대 zip + 본 저장소 데이터로 재실행한 기록이며, 상대 원본 outputs 폴더는 zip에 없어 문서 수치와의 차이는 데이터 해시 불일치·윈도 설정 차이로 설명할 수 있다.*
