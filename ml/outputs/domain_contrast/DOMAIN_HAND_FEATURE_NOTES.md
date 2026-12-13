# Real / sim, 좌우 손, 기존 피처 차이

학습 로그 91개(real 48, sim 43)를 기준으로 적은 기록이다. 테스트 CSV 열 이름은 sim 형식이다. 학습에서 real은 왼손, sim은 오른손이 잡았지만, 테스트에서 이 대응은 바뀔 수 있다.

숫자 원본:

- `hand_side_ranges.csv` — 손×도메인 궤적 범위
- `shared_feature_effects.csv` — 이름이 같은 피처 281개의 평균과 성공/실패 Cohen's d
- `carry_right_vs_carry_left.csv` — real `carry_right_*`와 sim `carry_left_*` 38쌍
- 손 궤적 원본: `ml/outputs/sim_right/hand_domain_probe.csv`

피처 뱅크 자체는 학습 당시 활성 팔만 본다. real 피처는 왼팔(`viz/outputs/episode_phase_features.csv` + `ml/outputs/novel_physics_features/`), sim 피처는 오른팔(`ml/outputs/sim_right/combined_feature_bank.csv`)이다.

## 1. 같은 로그 안에서 잡는 손과 아닌 손

잡는 손은 손가락 여섯 관절 표준편차가 더 큰 쪽이다. 91개 모두 손바닥 이동 거리가 더 긴 팔과 같다. real은 전부 왼손, sim은 전부 오른손이다.

| 지표 | real 왼손 (잡음) | real 오른손 | sim 왼손 | sim 오른손 (잡음) |
|---|---:|---:|---:|---:|
| 손바닥 경로 길이 (m, 중앙값) | 0.95 | 0.46 | 0.20 | 0.79 |
| 팔 관절속도 RMS (rad/s) | 0.44 | 0.22 | 0.07 | 0.22 |
| 손가락 닫힘 변화 `cl_span` | 1.57 | 0 | 0.06 | 0.74 |
| 손가락 관절 std | 0.66 | 0.009 | 0.043 | 0.23 |
| 팔 가동범위 평균 (rad) | 0.42 | 0.18 | 0.15 | 0.39 |

real 오른손 손가락은 사실상 정지(`cl_span` 최대 0)다. sim에서 안 잡는 왼손은 가끔 손가락이 움직인다(`cl_span` 최대 0.57, 손가락 std 최대 0.15). 그래도 에피소드 안에서는 잡는 손 손가락 std가 반대 손의 1.9배 이상이다.

팔 가동범위만 보면 sim 왼손이 0.49 rad까지 벌어지는 경우가 있어, 좌우를 가르는 기준으로는 약하다.

## 2. Real과 sim의 명령 특성

이 차이는 어느 손에서나 같다. 시간 간격을 보지 않는다.

| 지표 | real 양손 | sim 양손 |
|---|---:|---:|
| 팔 action이 직전 프레임과 같은 비율 | 0% | 17–47% |
| 팔 state–action RMSE (rad) | 잡는 손 0.042–0.069, 반대 손 0.020–0.040 | 0.087–0.285 |

Real은 매 프레임 새 목표가 나가고 측정 관절이 그 목표에 붙어 있다. Sim은 같은 목표를 유지하고, 측정값은 그 목표와 떨어져 있다. 판별은 두 조건이 같이 성립할 때 sim이다. 구현은 `viz/dataset_io.py`의 `detect_domain()`, `detect_grasp_hand()`.

같은 방향의 보조 차이(판별에는 쓰지 않음):

- 손바닥 속도가 1 cm/s 미만인 비율은 real 잡는 손이 0–3%, sim 잡는 손이 16–36%다. Sim 동작 사이에 정지 구간이 있다.
- 손바닥 jerk RMS와 고주파 속도 비율은 real이 더 크다. 프레임을 3개 중 1개만 남겨도 격차가 줄지 않고, 미분 격자 영향이 섞여 있어 도메인 키로는 쓰지 않았다.

## 3. 기존 피처가 갈리는 방식

이름 정의가 세 갈래다.

| 묶음 | real | sim |
|---|---|---|
| 공통 이름 | phase 191 + novel 90 = 281 | 같은 이름 |
| 운반 방향만 다름 | `carry_right_*` 38개 | `carry_left_*` 38개 |
| 한쪽에만 있음 | `retreat_*` | `descend_*`, `cube_*` |

Sim 피처에는 retreat가 없다. 놓은 뒤 프레임은 `other`라 집계에 들어가지 않는다. `cube_*`는 큐브 바닥면 착지를 손 FK로 추정한 sim 전용 피처다.

### 수준 자체가 다름

같은 이름이라도 값의 크기가 다르다. `approach_track_err_std` 평균은 real 0.034, sim 0.36이다. Sim action이 멀리 있는 웨이포인트라 추적 오차 숫자가 크다. `novel_post_release_omega_max` 평균은 real 0.78, sim 0.23이다. 같은 이름을 한 모델에 넣으면 스케일이 먼저 갈린다.

`carry_right_vy_mean` 평균은 −0.042(오른쪽으로 운반), 대응되는 `carry_left_vy_mean` 평균은 +0.021(왼쪽으로 운반)이다. 부호는 운반 방향이고, 성공/실패 효과는 둘 다 음수다(real d=−1.04, sim d=−0.17).

### 성공/실패 부호가 뒤집힘

공통 281개 중 |d|가 양쪽 모두 0.3 이상인데 부호가 반대인 피처는 57개다. 큰 것부터:

| 피처 | real d (성공−실패) | sim d |
|---|---:|---:|
| `novel_finger_sync_at_grasplift_mean` | +1.26 | −0.44 |
| `novel_post_release_omega_max` | +1.22 | −0.63 |
| `novel_post_release_omega_mean` | +1.05 | −0.50 |
| `novel_finger_sync_rms` | +1.05 | −0.40 |
| `novel_post_release_speed_max` | +0.96 | −0.71 |
| `novel_post_release_speed_mean` | +0.94 | −0.61 |
| `novel_palm_roll_place_std` | +0.99 | −0.37 |
| `novel_omega_place_maxabs` | +0.58 | −0.75 |
| `novel_omega_carryplace_maxabs` | +0.55 | −0.78 |

Real에서 놓은 뒤 각속도·속도가 큰 쪽은 성공과 같이 간다. 치우는 동작이 남아 있기 때문이다. Sim에서 그 값이 큰 쪽은 실패와 같이 간다. 놓은 뒤 기울고 회전하면 실패라는 기준과 맞다. 손가락 sync도 마찬가지다. Real 성공은 grasp 중 손가락 편차가 크고, sim 성공은 그 편차가 작다.

`carry_right_*`와 `carry_left_*` 38쌍 중에도 이런 부호 반전이 15쌍 있다.

### Strict5를 sim에 그대로 쓰면

| Strict5 | real d | sim에서의 대응 |
|---|---:|---|
| `approach_track_err_std` | −1.29 | 같은 이름 d=−0.13. 방향은 같으나 효과가 거의 없고, 값 수준은 약 10배 |
| `novel_finger_sync_at_grasplift_mean` | +1.26 | 같은 이름 d=−0.44. 부호 반대 |
| `novel_lift_closure_slope` | +1.03 | 같은 이름 d=+0.06. sim에서는 효과 없음 |
| `novel_post_release_omega_max` | +1.22 | 같은 이름 d=−0.63. 부호 반대 |
| `carry_right_vy_mean` | −1.04 | sim에는 없음. `carry_left_vy_mean` d=−0.17, 평균 부호는 반대 |

### 부호가 같은 쪽

|d|가 양쪽 모두 0.4 이상이고 부호가 같은 공통 피처는 15개다. 성공일수록 작은 쪽이 대부분이다.

- 접근이 과하지 않음: `approach_speed_maxabs`, `approach_speed_std`, `approach_joint_speed_std`, `approach_joint_acc_std`
- grasp·lift에서 손가락을 덜 과하게 닫음: `grasp_closure_mean/rms/maxabs`, `lift_closure_mean/rms/maxabs`, `novel_lift_closure_min`, `novel_finger_mean_mean/rms`
- `global_z_range`도 성공이 더 작다
- 예외로 `novel_post_release_vz_mean`만 성공 쪽이 더 크다(real +0.55, sim +0.52)

이 15개는 공통 후보로 남길 수 있다. 나머지 공통 피처, 특히 놓은 뒤 각속도와 손가락 sync는 도메인별로 따로 읽어야 한다.
