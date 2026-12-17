# Real 데이터와 Sim 데이터의 차이

학습에 쓰는 두 로그를 같은 기준으로 비교한 기록이다. Real은 `26_2_machinelearning_1st_data` 48개, sim은 `26_2_machinelearning_2nd_data` 43개다. 피처 비교는 real 왼팔 뱅크(`viz/outputs/episode_phase_features.csv`, `ml/outputs/novel_physics_features/`)와 sim 오른팔 뱅크(`ml/outputs/sim_right/combined_feature_bank.csv`)를 이름으로 맞춘 결과다. 손·명령 수치는 `hand_side_ranges.csv`, 피처별 효과는 `shared_feature_effects.csv`에 있다.

## 한 줄 요약

두 데이터는 성공/실패를 맞히는 문제라는 점만 같고, 물체, 손, 기록 속도, 명령 방식, 실패의 물리적 의미가 다르다. 이름이 같은 피처 281개 중 57개는 성공 쪽이 real과 sim에서 반대로 움직인다. 한쪽에서 고른 피처를 다른 쪽에 그대로 쓰면 부호가 뒤집히거나 효과가 사라진다.

## 1. 수집 조건

| 항목 | Real | Sim |
|---|---|---|
| 에피소드 | 48 (성공 27 / 실패 21, 성공 56%) | 43 (성공 17 / 실패 26, 성공 40%) |
| 물체 | 텀블러 | 큐브 |
| 환경 | 실로봇 | 시뮬레이션 |
| 학습 때 잡은 손 | 왼손 48/48 | 오른손 43/43 |
| 기록 간격 | 정확히 1/30초 (30 Hz) | 0.106–0.107초 (9.31–9.43 Hz) |
| 프레임 수 (최소 / 중앙 / 최대) | 266 / 326 / 516 | 158 / 184 / 352 |
| 길이 (최소 / 중앙 / 최대) | 8.8 / 10.8 / 17.2초 | 16.9 / 19.7 / 37.7초 |
| CSV 접두사 | `state.*`, `action.*` | `observation.state.*`, `action.*` |
| 손가락 열 이름 | `index, middle, pinky, ring, thumb_y, thumb_p` | `thumb, thumb_aux, index, middle, ring, pinky` |
| 팔 관절 이름·순서 | `sh_p, sh_r, sh_y, el_p, wr_y, wr_p, wr_r` 동일 | 동일 |

테스트 CSV는 sim 열 이름을 쓴다. 열 위치로 읽으면 손가락 순서가 어긋난다. 엄지 대응은 `thumb_y → thumb_aux`, `thumb_p → thumb`이다.

Sim이 프레임 수는 적은데 재생 시간은 길다. 중앙값 기준으로 프레임은 real의 56%이고, 시간은 1.8배다. 간격이 약 3.2배라서 생긴 차이다.

교수 확인으로는 기록 주기는 바뀌지 않는다. 손은 학습 때의 좌우가 테스트에서도 유지된다는 보장이 없다.

## 2. 동작과 성공의 의미

Real 왼손 순서: 접근 → 잡기 → 들기 → 오른쪽으로 운반 → 내려놓기 → 치우기.

Sim 오른손 순서: 오른쪽으로 이동 → 내리기 → 잡기 → 들기 → 왼쪽으로 이동 → 손을 펴서 놓기. 놓은 뒤는 과제 단계가 아니다.

Sim 실패는 공지 기준으로, 놓은 뒤 낙하를 포함해 물체가 크게 기울거나 회전하면 실패다. Real 실패는 텀블러를 집어 옮기는 과정 전체의 실패다. 같은 success/fail 열인데 가리키는 사건이 다르다.

## 3. 손 차이

잡는 손은 손가락 여섯 관절의 표준편차가 더 큰 쪽이다. 91개 모두 손바닥 경로가 더 긴 팔과 일치한다.

중앙값이다.

| 지표 | Real 왼손 (잡음) | Real 오른손 | Sim 왼손 | Sim 오른손 (잡음) |
|---|---:|---:|---:|---:|
| 손바닥 경로 (m) | 0.95 | 0.46 | 0.20 | 0.79 |
| 팔 관절속도 RMS (rad/s) | 0.44 | 0.22 | 0.07 | 0.22 |
| 팔 가동범위 평균 (rad) | 0.42 | 0.18 | 0.15 | 0.39 |
| 네 손가락 닫힘 변화 | 1.57 | 0 | 0.06 | 0.74 |
| 손가락 관절 std | 0.66 | 0.009 | 0.043 | 0.23 |

Real에서 안 잡는 오른손 손가락은 전 에피소드에서 정지다. Sim에서 안 잡는 왼손은 가만히 있지 않은 경우가 있다. 손가락 닫힘 변화 최대 0.57, 손가락 std 최대 0.15다. 에피소드 안에서 비교하면 잡는 손 손가락 std가 반대 손의 1.9배 이상이라 손 구분은 된다. 팔 가동범위만 보면 sim 왼손이 0.49 rad까지 올라가는 에피소드가 있어 경계가 약하다.

이 표의 좌우 배정은 학습 데이터의 배정이다. “왼손이면 real”로 읽으면 테스트에서 손이 바뀌는 순간 깨진다.

## 4. 명령이 기록되는 방식

시간 간격을 제외하고, 양손 모두에서 구간이 겹치지 않는 차이다.

| 지표 | Real | Sim |
|---|---|---|
| 팔 action이 직전 값과 같은 스텝 비율 | 0% (양손, 48개 전부) | 17–47% |
| 팔 state–action RMSE | 잡는 손 0.042–0.069 rad, 반대 손 0.020–0.040 rad | 양손 0.087–0.285 rad |
| 손바닥 속도 1 cm/s 미만 비율 (잡는 손) | 0–3% | 16–36% |

Real은 조작자가 매 프레임 새 목표를 보내고, 로봇이 그 목표를 바짝 따라간다. Sim은 목표를 한동안 유지하는 웨이포인트이고, 측정 관절은 그 목표와 떨어져 있다. Real 로그를 3프레임에 하나면 남겨도 이 두 간격은 유지된다. 30 Hz와 9.3 Hz를 다른 이름으로 부른 것이 아니다.

그래서 `approach_track_err_std` 평균이 real 0.034, sim 0.36이다. 이름은 같아도 sim 숫자는 약 10배 크다.

손바닥 jerk와 속도의 고주파 비율도 real이 크다. 프레임을 성기게 뽑으면 격차가 줄지 않아, 샘플 간격이 미분에 섞인 양이라 도메인을 나누는 키로는 쓰지 않는다.

## 5. 피처 뱅크가 어긋나는 지점

| 묶음 | Real | Sim |
|---|---|---|
| 공통 이름 | 281개 (phase 191 + novel 90) | 같은 이름 |
| 운반 방향만 다름 | `carry_right_*` 38개 | `carry_left_*` 38개 |
| 한쪽에만 있음 | `retreat_*` | `descend_*`, `cube_*` |

Real 피처는 왼팔 phase에 retreat까지 포함한다. Sim 피처는 오른팔 phase이고, 놓은 뒤는 `other`라 retreat 집계가 없다. `cube_*` 28개는 큐브 pose가 CSV에 없어서, 손바닥 기울기·각속도·놓는 속도로부터 착지 위험을 추정한 sim 전용 양이다.

공통 281개의 성공−실패 Cohen's d 중앙 절댓값은 real 0.40, sim 0.31이다. 평균 크기의 중앙 비율(|sim| / |real|)은 0.50이다. 같은 이름이라도 sim 값이 대체로 더 작지만, 추적 오차처럼 반대로 커지는 축도 있다.

### 부호가 반대인 피처

|d|가 양쪽 모두 0.3 이상인데 부호가 반대인 피처는 57개다.

| 계열 | 개수 | 읽는 법 |
|---|---:|---|
| 손 기울기·각속도 (`novel_omega`, `novel_palm_*`) | 19 | Real 성공은 놓은 뒤 움직임이 크고, sim 성공은 작다 |
| `global_*` | 12 | 전 구간 요약이 과제 정의 차이를 그대로 받는다 |
| `place_*` | 12 | 놓기 구간의 속도·충격 방향이 반대다 |
| 손가락 sync·thumb gap | 7 | Real 성공은 grasp 중 편차가 크고, sim 성공은 작다 |
| `novel_post_release_*` | 4 | 위 각속도·속도와 같은 현상 |

대표 수치다. d는 성공 평균에서 실패 평균을 뺀 방향이다.

| 피처 | Real d | Sim d | Real 평균 | Sim 평균 |
|---|---:|---:|---:|---:|
| `novel_finger_sync_at_grasplift_mean` | +1.26 | −0.44 | 0.016 | 0.181 |
| `novel_post_release_omega_max` | +1.22 | −0.63 | 0.78 | 0.23 |
| `novel_post_release_omega_mean` | +1.05 | −0.50 | 0.41 | 0.20 |
| `novel_finger_sync_rms` | +1.05 | −0.40 | 0.024 | 0.185 |
| `novel_post_release_speed_max` | +0.96 | −0.71 | 0.15 | 0.024 |
| `novel_palm_roll_place_std` | +0.99 | −0.37 | 0.094 | 0.090 |
| `novel_omega_place_maxabs` | +0.58 | −0.75 | 0.63 | 0.23 |
| `novel_omega_carryplace_maxabs` | +0.55 | −0.78 | 0.65 | 0.27 |

Real의 놓은 뒤 큰 각속도는 손을 치우는 동작과 겹쳐 성공 쪽에 남는다. Sim에서는 그 회전이 실패 정의다. 그래서 Strict5의 `novel_post_release_omega_max`와 `novel_finger_sync_at_grasplift_mean`은 sim에서 부호가 반대다.

`carry_right_*` 대 `carry_left_*` 38쌍 중에도 부호가 반대인 쌍이 15개다. `carry_right_vy_mean` 자체는 평균 −0.042, d=−1.04다. 대응되는 `carry_left_vy_mean`은 평균 +0.021, d=−0.17이다. 평균 부호는 운반 방향 때문에 반대이고, 성공/실패 효과는 같은 방향이지만 sim에서는 약하다. 이 피처는 sim 뱅크에 이름이 없어 Strict5 목록을 그대로 넣을 수 없다.

`novel_lift_closure_slope`는 real d=+1.03, sim d=+0.06으로 부호는 같으나 sim에서는 효과가 없다.

### 부호가 같은 피처

|d|가 양쪽 모두 0.4 이상이고 부호가 같은 피처는 15개, 0.3 이상까지 넓히면 25개다. 성공일수록 작은 쪽이 대부분이다.

- 접근이 과하지 않음: `approach_speed_maxabs` (real −0.82, sim −0.62), `approach_speed_std`, `approach_joint_speed_std`, `approach_joint_acc_std`
- 잡기와 들기에서 손가락을 과하게 닫지 않음: `grasp_closure_mean/rms/maxabs`, `lift_closure_mean/rms/maxabs`, `novel_lift_closure_min`, `novel_finger_mean_mean/rms`
- 전체 높이 변화가 작음: `global_z_range` (real −0.63, sim −0.46)
- 예외로 `novel_post_release_vz_mean`만 성공 쪽이 더 크다 (real +0.55, sim +0.52)

접근 안정과 grasp·lift의 닫힘 양은 두 과제에서 같은 방향으로 성공과 연결된다. 놓은 뒤의 회전과 손가락 sync는 그렇지 않다.

## 6. 모델을 어떻게 읽어야 하는지

한 로지스틱에 281개를 그대로 넣으면, 부호가 반대인 57개가 계수를 서로 상쇄한다. Real에서 맞춘 Strict5를 sim에 얹으면 `carry_right_vy_mean`은 열이 없고, 각속도와 손가락 sync는 정답 방향이 반대이며, 추적 오차는 숫자 규모가 다르다.

남길 수 있는 공통 축은 접근 속도와 grasp·lift 닫힘처럼 부호가 같은 소수다. 놓은 뒤 회전, 운반 방향, retreat, descend, 큐브 착지 추정은 도메인별 머리로 따로 두어야 한다. 도메인 키는 기록 간격이 아니라 명령 유지 비율과 state–action 오차이고, 잡는 손은 손가락 움직임이 큰 쪽으로 고른다. 구현은 `viz/dataset_io.py`의 `detect_domain()`, `detect_grasp_hand()`다.
