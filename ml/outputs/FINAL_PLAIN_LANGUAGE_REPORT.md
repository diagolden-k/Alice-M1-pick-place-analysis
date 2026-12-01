# Alice M1 tip-over 분류: 쉽게 읽는 종합 보고서

작성 기준일: 2026-12-01 (Asia/Seoul)  
데이터: 에피소드 **48개** (success/fail 라벨)  
최종 후보 모델: **locked5 + strict novel-3 (= plus3)**, Logistic Regression

이 문서는 지금까지의 leakage-safe 프로토콜, 신규 물리 피처, 엄격 선별, plus3 검증·강건성·설정 스윕 결과를 **한 번에** 이해할 수 있게 정리합니다.  
더 자세한 기술 종합(검증 전수 열거·신뢰/비신뢰)은 `PLUS3_COMPREHENSIVE_REPORT.md`를 보세요.

---

## 0. 한 줄 요약

로봇이 병을 집었다 놓는 동작의 **관절/손 궤적**만으로 “쓰러질 위험이 큰 동작인가?”를 가리는 **작은 선형 분류기**입니다.  
지금 데이터(48개) 안에서는 plus3가 locked5보다 여러 검증에서 더 낫거나 비슷하고, **특히 confirm에서 이득**이 큽니다.  
다만 숫자는 **같은 48개 안에서 나온 것**이라, **새 에피소드에서의 일반화**는 아직 미지수입니다.

| 구분 | 기대해도 되는 것 | 아직 미지수 |
| --- | --- | --- |
| 같은 데이터·같은 프로토콜 | plus3가 locked5보다 confirm/nested/.632에서 유리 | 새 로봇/물체/세션에서의 정확도 |
| 피처 의미 | 8개 모두 tip-over 메커니즘과 연결 가능 | 비전·힘센서 없이도 충분한지 |
| 모델 형태 | balanced LogReg + C 튜닝 + 표준스케일 | RF/트리/다른 모델로 바꿔도 이득인지 (대체로 아님) |
| 숫자 자체 | “약 90%대”가 **낙관적 상한에 가깝다**는 인식 | confirm 94%를 그대로 일반화 성능으로 인용 |

---

## 1. 무엇을 푸는 문제인가?

각 에피소드는 Alice M1이 **집기 → 들어올리기 → 옮기기 → 내려놓기 → 손 떼기**를 수행한 기록입니다.  
라벨은 대략:

- **success (1):** 병이 결국 세워진 채 성공
- **fail (0):** tip-over 등으로 실패

목표는 “실패/성공을 맞히는 점수”뿐 아니라, **물리적으로 말이 되는 원인 신호**를 남기는 것입니다.  
그래서 픽셀 분류기보다 **위상별 운동학 피처**를 썼습니다.

---

## 2. 모델이 어떤 식으로 작동하는가?

### 2.1 입력: 8개 숫자 (plus3)

| 피처 | 쉬운 의미 | tip-over와의 연결 |
| --- | --- | --- |
| `approach_track_err_std` | 접근할 때 손끝 궤적이 얼마나 흔들리나 | 접촉/충돌 위험 |
| `approach_speed_maxabs` | 접근 최고 속도 | 충격·과도한 진입 |
| `lift_closure_std` | 들어올릴 때 손 닫힘의 변동 | 그립 불안정 |
| `carry_right_vy_mean` | 운반 중 옆으로 미는 속도 | 놓을 때 남은 횡방향 관성 |
| `prop_retreat_burst_speed` | 손 연 직후 빠지는 속도 | 걸림/잡아채기 |
| `novel_finger_sync_at_grasplift_mean` | 집고 들 때 손가락이 따로 노는 정도 | 불균일 그립 |
| `novel_lift_closure_slope` | 리프트 중 손 닫힘이 풀리는 추세 | 슬립 |
| `novel_post_release_omega_max` | 손 뗀 뒤 손목/팜 각속도 피크 | 릴리스 순간 요동 |

앞 5개는 **locked5**(동결된 기본 세트), 뒤 3개는 엄격 게이트를 통과한 **novel add-on**입니다.

### 2.2 계산 한 줄

1. 결측은 중앙값으로 채움  
2. 각 피처를 표준화 (평균 0, 분산 1)  
3. Logistic Regression이 가중치 \(w\)를 학습  
4. 성공 확률 비슷한 점수: \(\sigma(w·x + b)\)  
5. 기본 임계값 0.5로 success/fail 예측  

직관적으로: **위험 쪽 움직임이 크면 가중치가 실패 쪽으로 기울고**, 반대면 성공 쪽입니다.

### 2.3 학습에서 바꾸는 것 / 안 바꾸는 것

- **바꿔도 됨 (프로토콜 허용):** 규제 강도 `C` (explore 안에서만 CV로 고름)  
- **바꾸면 안 됨 (동결):** 어떤 피처를 쓸지 (48개로 다시 낚시 금지)  
- **권장 고정:** `class_weight=balanced`, L2, Standard/Robust 스케일, threshold 0.5  

설정 스윕에서 `C`를 크게 고정하거나 스케일을 끄거나 L1을 쓰면 성능이 눈에 띄게 떨어졌습니다.

---

## 3. 왜 “그냥 정확도 94%”라고 말하면 안 되나?

### 3.0 처음 보는 분용: 우리가 한 일과 속았던 지점

1. **하려던 일:** 로봇 손/관절 궤적만으로 tip-over 실패를 가리기.  
2. **처음에 한 일:** 48개 **전체**로 “잘 가르는 피처”를 고른 뒤 CV → Acc ≈ **94%**.  
3. **문제 발견:** 그 94%는 **답을 보고 시험 문제를 만든 뒤 같은 시험으로 채점**한 것(selection leakage). fold마다 train만으로 다시 고르면 ≈ **67–71%**로 떨어짐.  
4. **고친 방법:** explore에서만 고르고 **피처 동결** → confirm은 한 번만 채점 (locked5). 이후 물리 novel 피처를 엄격 게이트로 3개만 추가 (plus3).  
5. **같은 함정 재확인:** 지금도 “자유롭게 다시 고르면” optimistic ≈92%로 보이지만, nested로 하면 ≈80%대·동결 plus3가 이김.  
6. **아직 못 닫은 것:** 새 에피소드에서의 일반화. plus3도 이 48개 explore 정보를 썼으므로 soft leakage가 남음.

초기에 전역 top-|d|로 고른 큰 피처셋은 **같은 라벨을 보고 고른 뒤 다시 평가**해서 ~94%처럼 보였지만, 이는 **선택 누수(selection leakage)** 입니다.  
정직한 프로토콜로 바꾸면 보통 **0.67–0.90대**로 내려갑니다.  
위험 유형별 반박 표는 `PLUS3_COMPREHENSIVE_REPORT.md` §0.5를 보세요.

그래서 이 프로젝트는:

1. 피처를 **먼저 고정**하고  
2. 에피소드를 **explore(학습/튜닝) / confirm(한 번만 채점)** 으로 나누고  
3. confirm에서는 **피처를 다시 고르지 않음**

을 규칙으로 삼았습니다.

**주의:** novel 3개는 explore 라벨이 들어간 엄격 게이트로 골랐기 때문에, 이 48개에 한해서는 “완전 사전 지정”은 아닙니다.  
문서상 지위는 **외부 데이터에서 a priori로 확정할 후보 add-on** 입니다.

---

## 4. 결과 숫자는 어떻게 나왔나? (핵심 표)

프로토콜 LogReg, train에서 `C` 튜닝 기준 (no-new-data suite / settings 기본값).

| 지표 | locked5 | plus3 | 읽는 법 |
| --- | ---: | ---: | --- |
| Confirm 정확도 | 0.765 | **0.941** | 고정 분할의 최종 한 번 채점 (plus 유리) |
| Confirm Bayes 평균 [95%] | 0.74 [0.52–0.90] | 0.90 [0.73–0.99] | confirm n=17이라 구간이 넓음 |
| LOO 정확도 | 0.896 | 0.896 | 한 개씩 빼서 테스트; 둘 비슷 |
| Nested CV | 0.875 | **0.896** | 바깥 폴드마다 C 다시 튜닝 |
| .632 보정 정확도 | 0.861 | **0.901** | 낙관 보정된 요약 성능 |
| LOO Brier | 0.116 | 0.118 | 확률 보정 품질 (낮을수록 좋음; 거의 동등) |

### Confirm에서 plus3가 고친 사례

이전 locked false negative 중 **에피소드 33, 34**를 plus3가 맞게 고쳤고, 그 분할에서 **깨진 케이스(broken)는 0**이었습니다.  
(영상 상으로는 둘 다 최종적으로는 세워진 성공인데, 동작이 fail-like해서 locked가 실패로 본 유형입니다.)

### 계수 부호의 직관 (부트스트랩에서 부호 안정)

대략:

- 접근 흔들림·접근 속도·횡방향 운반 ↑ → 실패 쪽  
- 손가락 동기·리프트 슬립 기울기·릴리스 각속도 관련 novel 항은 학습된 방향으로 **부호가 안정적**(8/8 stable_sign)

VIF는 모두 ~2.3 이하로, 8개가 서로 완전히 복제되지는 않습니다.

---

## 5. 검증을 무엇을 했고, 각각 무엇을 말하나?

### 5.1 이미 끝난 검증 메뉴 (신규 데이터 불필요)

1. **Explore/Confirm 1회 채점** — 최종 주장용 1차 숫자  
2. **LOO / k-fold / Nested CV** — 분할을 바꿔도 버티는지  
3. **.632 / .632+** — “학습 데이터에 익숙해서 생긴 낙관” 보정  
4. **순열 검정** — 라벨을 섞으면 성능이 무너지는지 (우연 아닌지에 가까움)  
5. **Bayes/Wilson 구간** — confirm n이 작을 때 불확실성  
6. **McNemar / Wilcoxon** — locked vs plus를 짝지어 비교  
7. **LOFO ablation** — 피처 하나 빼면 LOO가 얼마나 떨어지는지  
8. **계수 부트스트랩 안정성** — 가중치 부호가 뒤집히지 않는지  
9. **VIF / 조건수** — 다중공선성  
10. **학습곡선·라벨 노이즈** — 데이터/라벨이 지저분해져도  
11. **다중 모델·노이즈·증강·스플릿** — 설정/모델 바꿔도  
12. **설정 스윕** — C, class_weight, scaler, penalty, threshold 등  

상세 파일:

- `ml/outputs/locked_plus_strict3_validation/`  
- `ml/outputs/locked_plus_strict3_robustness/`  
- `ml/outputs/plus3_no_new_data_suite/`  
- `ml/outputs/plus3_settings_sweep/`  
- `ml/outputs/strict_feature_shortlist/`  

### 5.2 강건성에서 배운 것

- **프로토콜 LogReg(C 튜닝):** plus3 이득이 가장 또렷 (confirm 0.765→0.941)  
- **다른 모델:** 승/무/패 혼재. RF·NB·약한 C의 LogReg는 이득, Ridge·일부 트리는 손해 가능  
- **설정:** `C`와 **스케일링**, **L2 vs L1**이 제일 민감  
- 권장 고정값에서 설정축 매칭 시 P(plus≥locked) ≈ **0.86**

---

## 6. 믿어도 되는 것 / 기대해도 되는 것

### 믿어도 되는 쪽 (조건부)

1. **“큰 피처풀에서 마구 고르면 점수가 부풀려진다”**는 진단  
2. **locked5는 물리적으로 말이 되는 최소 세트**라는 점  
3. **plus3의 3개 novel은 같은 48개 기준 엄격 게이트를 통과**했고, locked와 과도하게 복제되지 않음 (VIF·상관 가지치기)  
4. **같은 프로토콜·LogReg·C 튜닝**에서는 plus3가 locked5보다 confirm/nested/.632에서 유리하거나 동등  
5. **설정 실수(큰 C, scaler 없음, L1)** 를 하면 성능이 무너진다는 실무 교훈  
6. 오탐/미탐 중 일부는 “진짜 랜덤”이 아니라 **성공했지만 fail-like한 동작**(33, 34 등)이라는 질적 이해  

### 기대해도 되는 것 (제품/실험 관점)

- 새 데이터를 모을 때 **plus3 8피처를 a priori로 고정**하고 계수만 재학습하는 실험  
- 실패 리뷰 시 8개 신호를 **체크리스트**로 쓰기 (접근 흔들림, 그립 동기, 리프트 슬립, 릴리스 각속도 등)  
- “정확도 한 숫자” 대신 **confirm + LOO + .632 + 구간**을 같이 보고하기  

---

## 7. 아직 미지수인 것

1. **새 에피소드 배치**에서의 정확도 (유일한 진짜 일반화 검증)  
2. 다른 병/마찰/속도 스케줄/카메라 세팅으로의 **도메인 이동**  
3. 힘/토크·비전을 넣으면 novel 3개가 **남는 정보**인지  
4. confirm 94%의 **재현폭** — n=17이라 Bayes 구간이 넓음  
5. 임계값·비용(실패 놓침 vs 성공 과잉경고)을 바꾼 운영점  
6. soft leakage: novel 선정에 이 48개의 explore 정보가 이미 들어감 → 외부에서 한 번 더 확인 필요  
7. 캘리브레이션 slope가 1에서 멀어 확률값을 **그대로 신뢰도**로 쓰기엔 부족  

---

## 8. 실무적으로 이렇게 쓰면 된다

### 지금 채택할 운영 정의

```text
모델: Logistic Regression
피처: LOCKED_PLUS_STRICT3.json 의 8개 (동결)
전처리: median impute + StandardScaler
class_weight: balanced
C: 학습 분할에서만 CV로 선택 (보통 ~0.1)
threshold: 0.5
평가: 새 데이터에서는 피처 재선택 금지, 계수만 적합
```

### 보고할 때 문장 예시

- 좋은 예: “동일 48개·leakage-safe 분할에서 plus3 confirm 정확도는 0.94였고, nested/.632도 locked5 대비 소폭 상승했다. 외부 일반화는 미검증.”  
- 나쁜 예: “우리 모델 정확도는 94%다.” (누수·표본·프로토콜 맥락 삭제)

---

## 9. 파일 지도 (더 깊게 보고 싶을 때)

| 궁금한 것 | 파일 |
| --- | --- |
| 동결 피처 정의 | `ml/frozen_protocol/LOCKED_FEATURES.json`, `LOCKED_PLUS_STRICT3.json` |
| 프로토콜 규칙 | `ml/frozen_protocol/PROTOCOL.md` |
| plus3 본검증 | `ml/outputs/locked_plus_strict3_validation/validation_report.md` |
| 모델/데이터 변형 | `ml/outputs/locked_plus_strict3_robustness/robustness_report.md` |
| 무추가데이터 전체 메뉴 | `ml/outputs/plus3_no_new_data_suite/suite_report.md` |
| 설정 민감도 | `ml/outputs/plus3_settings_sweep/settings_sweep_report.md` |
| 엄격 선별 과정 | `ml/outputs/strict_feature_shortlist/strict_shortlist_report.md` |
| 물리·영상 오분류 | `ml/outputs/feature_physics_failure_review.md` |

---

## 10. 마지막 정리

1. **작동 방식:** 8개 운동학 신호를 표준화한 뒤 선형 로지스틱으로 성공/실패를 가름.  
2. **결과:** 이 데이터·프로토콜 안에서는 plus3가 설득력 있는 개선(특히 confirm).  
3. **믿을 만한 것:** 누수 진단, 피처 물리성, “LogReg+튜닝C+스케일” 조합의 상대적 우위, 설정 실패 모드.  
4. **미지수:** 새 데이터 일반화, 확률 캘리브레이션, 다른 센서/도메인.  

다음 한 걸음이 있다면 코드를 더 복잡하게 만들기보다, **같은 8피처로 새 에피소드만 모아서 confirm을 다시 채점**하는 것입니다.
