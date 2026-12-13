# Sim-right bundle (2nd dataset)

1st 데이터 Strict5와 **분리된** 시뮬레이션·오른손 파이프라인입니다.

## 한줄 요약

- N=43 (success 17 / fail 26), ~9.3 fps, right-hand phases (`descend`, `carry_left`; **no retreat**)
- Strict5 피처 재사용 금지 → explore-only 재선별
- Place = 손 펴서 놓기만; 이후 프레임은 phase 피처에서 제외 (`other`)

## 실행

```bash
python3 ml/build_sim_right_feature_bank.py
python3 ml/build_cube_landing_features.py   # cube upright-landing proxies (no object pose in CSV)
python3 ml/run_sim_right_baseline.py
python3 ml/build_sim_right_feature_bank.py --novel-only
python3 ml/select_sim_right_strict.py       # 1st-style mechanism gates
python3 ml/run_sim_right_fall_protocol.py   # 2nd-only fall window + abstain
```

라벨이 “큐브가 바닥면으로 착지했는가”에 가깝다면, primary freeze는 `cube_*` 피처를 우선한다.
(손 FK만으로: carry tip/ω 안정성 + release 충격 + 짧은 release_tail)

## 산출물

| 경로 | 내용 |
| --- | --- |
| `ml/outputs/sim_right/dataset_profile.json` | 데이터 프로파일 |
| `ml/outputs/sim_right/combined_feature_bank.csv` | phase + novel + cube 피처 |
| `ml/outputs/sim_right/cube_landing_features.csv` | 착지/전복 프록시 |
| `ml/outputs/sim_right/baseline/SIMRIGHT_BASELINE_REPORT.md` | 베이스라인 리포트 |
| `ml/outputs/sim_right/baseline/LOCKED_SIMRIGHT_FEATURES.json` | 고정 피처 (cube5 우선) |
