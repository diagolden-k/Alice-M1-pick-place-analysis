# Strict5 bundle

Strict5 관련 **코드 + 결과**만 모은 폴더입니다.  
(원본은 `ml/select_*.py`, `ml/scripts/`, `ml/outputs/`에도 그대로 남아 있고, 여기가 정리본입니다.)

## Strict5 피처 (고정)

```
approach_track_err_std
novel_finger_sync_at_grasplift_mean
novel_lift_closure_slope
novel_post_release_omega_max
carry_right_vy_mean
```

정의 파일: `frozen/STRICT5_FEATURES.json`

피처풀 · 선별 근거 · 검증 · 누수 제외 적용과, 앞부분 용어 해설을 모은 PDF: `report/Strict5_Stakeholders_Report.pdf`  
재생성: `python ml/strict5/report/build_strict5_pdf_report.py`

## 폴더 구조

```text
ml/strict5/
├── README.md                          ← 이 파일
├── frozen/
│   ├── STRICT5_FEATURES.json          ← Strict5 정체
│   └── LOCKED_PLUS_STRICT3.json       ← 참고: locked5 + strict novel3
├── code/
│   ├── select_strict_feature_shortlist.py   # ① 게이트 선별
│   ├── strict5_split_stress.py              # ② 크기·특성 스트레스
│   ├── test8_heldout_reselection.py         # ③ Test8 제외 재선별·Acc
│   ├── episode_error_analysis.py            # ⑥ 에피소드별 오분류
│   └── strict5_leakage_free_5fold.py        # ④ 누수 제외 5-fold
└── results/
    ├── 01_selection/                  # 선별 리포트·게이트 CSV·숏리스트
    ├── 02_split_stress/               # size/character 스트레스
    ├── 03_test8_heldout/              # 누수 제외 빈도 + Test8 Acc
    ├── 04_leakage_free_5fold/         # 테스트 fold를 빼고 다시 선별한 5-fold
    └── 06_episode_errors/             # 고정/자유 × n_test 오분류 에피소드
```

## 결과 읽는 순서

| 단계 | 보고서 | 한줄 |
| ---: | --- | --- |
| 1 | `results/01_selection/STRICT5_SELECTION_PROCESS_REPORT.md` | 389→5 게이트 선별 과정 |
| 1b | `results/01_selection/strict_shortlist_report.md` | 원 숏리스트 요약 |
| 2 | `results/02_split_stress/STRICT5_SPLIT_STRESS_REPORT.md` | test 크기·분포 스트레스 |
| 3 | `results/03_test8_heldout/TEST8_HELDOUT_RESELECTION_REPORT.md` | 누수 지점 + Test8 제외 빈도·Acc |
| 4 | `results/04_leakage_free_5fold/LEAKAGE_FREE_5FOLD_REPORT.md` | 테스트 fold 제외 재선별 5-fold |
| 6 | `results/06_episode_errors/EPISODE_ERROR_REPORT.md` | 고정/자유 선별이 틀리는 에피소드 |

### 핵심 숫자 (이미 계산된 결과)

- Confirm Acc (원 선별 직후, explore-only 게이트): **0.706**
- 층화 랜덤 stress Acc: **~0.87–0.90** (adversarial ~0.73–0.78)
- Test8 제외 one-shot 선별 → Test8 Acc: **0.875**
- Test8 제외 반복 선별 → Test8 Acc mean: **~0.82–0.85**
- 누수 제외 5-fold (fold마다 다시 선별): fold Acc 평균 **0.896**, pooled **0.896**
- 구조적 하드 에피소드: **2, 24, 44** (고정/자유 모두 거의 항상 오분류)

## 재실행

데이터 캐시(`augmented_feature_cache.csv`, `novel_physics_features.csv`)는 레포 `ml/outputs/`에 있다고 가정합니다.

```bash
# ① 게이트 선별 → results/01_selection
python ml/strict5/code/select_strict_feature_shortlist.py

# ② Strict5 고정 스트레스 → results/02_split_stress
python ml/strict5/code/strict5_split_stress.py

# ③ Test8 holdout 재선별 → results/03_test8_heldout
python ml/strict5/code/test8_heldout_reselection.py

# ④ 누수 제외 5-fold → results/04_leakage_free_5fold
python ml/strict5/code/strict5_leakage_free_5fold.py

# ⑥ 에피소드별 오분류 → results/06_episode_errors
python ml/strict5/code/episode_error_analysis.py
```

## 이 번들에 안 넣은 것 (관련만 있고 Strict5 전용 아님)

- Plus3 전체 검증 스위트: `ml/validate_locked_plus_strict3*.py`, `ml/outputs/plus3_*`
- Soft-leakage free selection 일반 분석: `ml/analyze_soft_leakage_free_selection.py`
- 상대팀 프로토콜 리플레이: `ml/outputs/other_protocol_replay/` (Strict5 점수는 그 안에 일부 포함)

원본 경로 매핑:

| 번들 | 원본 |
| --- | --- |
| `code/select_strict_feature_shortlist.py` | `ml/select_strict_feature_shortlist.py` |
| `code/strict5_split_stress.py` | `ml/scripts/strict5_split_stress.py` |
| `code/test8_heldout_reselection.py` | `ml/scripts/test8_heldout_reselection.py` |
| `results/01_selection/` | `ml/outputs/strict_feature_shortlist/` |
| `results/02_split_stress/` | `ml/outputs/strict5_split_stress/` |
| `results/03_test8_heldout/` | `ml/outputs/test8_heldout_reselection/` |
