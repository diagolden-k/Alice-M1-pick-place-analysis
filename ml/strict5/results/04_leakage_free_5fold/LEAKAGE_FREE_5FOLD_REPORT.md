# 누수 제외 5-fold

각 fold의 테스트 에피소드는 효과크기, 순열검정, FDR, 안정성 bootstrap에 들어가지 않습니다.
피처는 나머지 4개 fold에서만 Strict 게이트로 다시 고르고, C도 그 학습 fold 안에서만 고른 뒤 테스트 fold를 한 번 채점합니다.

- 분할: StratifiedKFold k=5, shuffle, seed=42
- 순열 1000회, 안정성 bootstrap 60회 (학습 fold 안에서만)
- 모델: LogReg L2, class_weight=balanced, StandardScaler

## 결과

- 누수 제외 fold Acc 평균: **0.896** ± 0.106
- 누수 제외 pooled Acc (48명을 한 번씩): **0.896**
- 같은 예측의 balanced Acc 0.897, 실패 recall 0.905
- 참고: 같은 fold에 역사적 Strict5를 고정하면 fold Acc 평균 0.916, pooled 0.917
  (이 목록은 48개 전체를 보고 고른 것이라 누수 제외 점수가 아닙니다.)

| fold | test n | tier | 고른 피처 수 | 원래 5개 중 | Acc | bal | fail recall | 고정 Strict5 Acc |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 10 | STRICT | 5 | 5/5 | 0.900 | 0.900 | 1.000 | 0.900 |
| 2 | 10 | STRICT | 5 | 4/5 | 0.800 | 0.833 | 1.000 | 0.900 |
| 3 | 10 | STRICT | 5 | 4/5 | 1.000 | 1.000 | 1.000 | 1.000 |
| 4 | 9 | STRICT | 5 | 5/5 | 0.778 | 0.750 | 0.500 | 0.778 |
| 5 | 9 | STRICT | 5 | 4/5 | 1.000 | 1.000 | 1.000 | 1.000 |

### fold별 숏리스트

- fold 1 (STRICT): `approach_track_err_std,novel_post_release_omega_max,novel_finger_sync_at_grasplift_mean,novel_lift_closure_slope,carry_right_vy_mean`
  - test episodes: 1,5,10,15,21,24,29,32,43,47
- fold 2 (STRICT): `approach_track_err_std,novel_finger_sync_at_grasplift_mean,cand_post_open_joint_speed,novel_post_release_omega_max,novel_lift_closure_slope`
  - test episodes: 2,6,7,16,20,27,28,30,38,48
- fold 3 (STRICT): `novel_lift_closure_slope,approach_track_err_std,novel_palm_roll_place_maxabs,novel_finger_sync_at_grasplift_mean,carry_right_vy_mean`
  - test episodes: 8,18,22,25,33,35,36,37,39,42
- fold 4 (STRICT): `novel_finger_sync_at_grasplift_mean,novel_post_release_omega_max,approach_track_err_std,novel_lift_closure_slope,carry_right_vy_mean`
  - test episodes: 4,9,12,13,23,34,41,44,46
- fold 5 (STRICT): `approach_track_err_std,novel_finger_sync_at_grasplift_mean,carry_right_vz_mean,carry_right_vy_mean,novel_post_release_omega_max`
  - test episodes: 3,11,14,17,19,26,31,40,45

## 읽는 법

테스트 fold의 라벨은 피처를 고르는 데 쓰이지 않았습니다.
그래도 피처 후보 389개 자체는 이 48개 배치를 보고 만든 은행이라, 이름 수준의 soft leakage는 남아 있습니다.
고정 Strict5 열은 같은 분할에서 ‘이미 고른 5개’의 점수입니다.
