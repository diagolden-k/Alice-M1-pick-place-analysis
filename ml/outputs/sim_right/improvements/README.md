# `sim_right` 성능 개선 및 심층 검증 번들

## 실행 방법 (프로젝트 루트 기준)

전체 파이프라인(1차 벤치마크 → 2차 심층 검증 → PDF 보고서 생성)을 한 번에 실행하려면:

```bash
python ml/run_sim_right_improvements.py
```

개별 단계 실행:

```bash
python ml/evaluate_sim_right_improvements.py
python ml/validate_sim_right_winners.py
python ml/build_sim_right_improvement_pdf.py
```

## 포함 파일

- **실행 스크립트 (`ml/`)**:
  - `run_sim_right_improvements.py` — 전체 일괄 실행기
  - `evaluate_sim_right_improvements.py` — 7가지 개선 방법 + 3가지 베이스라인 벤치마크
  - `validate_sim_right_winners.py` — 상위 모델 순열 검정 · Bootstrap CI · Ablation · 증강 일관성 검증
  - `build_sim_right_improvement_pdf.py` — 차트 5종 및 6페이지 PDF 보고서 생성기
- **보고서 및 산출물 (`ml/outputs/sim_right/improvements/`)**:
  - `Sim_Right_Improvement_Report.pdf` — 최종 PDF 보고서
  - `SIM_RIGHT_IMPROVEMENT_REPORT.md` — 마크다운 요약 보고서
  - `figures/` — 보고서 삽입 차트 5종 (`fig1`~`fig5.png`)
  - `improvement_benchmark.csv`, `improvement_summary.json`, `all_43_features_merged.csv`
  - `validation/winner_validation_summary.json`, `validation/loo_episode_predictions.csv`
