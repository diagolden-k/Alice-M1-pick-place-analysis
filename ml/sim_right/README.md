# Sim-right bundle (2nd dataset)

1st 데이터 Strict5와 **분리된** 시뮬레이션·오른손 파이프라인입니다.

## 한줄 요약

- N=43 (success 17 / fail 26), ~9.3 fps, right-hand phases (`descend`, `carry_left`)
- Strict5 피처 재사용 금지 → explore-only 재선별
- Primary freeze confirm Acc ≈ **0.69** (physics top-5); LOO ≈ majority (신호는 있으나 약함)

## 실행

```bash
python3 ml/build_sim_right_feature_bank.py
python3 ml/run_sim_right_baseline.py
```

## 산출물

| 경로 | 내용 |
| --- | --- |
| `ml/outputs/sim_right/dataset_profile.json` | 데이터 프로파일 |
| `ml/outputs/sim_right/combined_feature_bank.csv` | phase + novel 피처 |
| `ml/outputs/sim_right/baseline/SIMRIGHT_BASELINE_REPORT.md` | 베이스라인 리포트 |
| `ml/outputs/sim_right/baseline/LOCKED_SIMRIGHT_FEATURES.json` | 고정 피처 (physics5) |
