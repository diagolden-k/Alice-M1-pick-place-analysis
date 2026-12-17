# `sim_right` Clustering & Quality Metric 코드 폴더

2nd 시뮬레이션 데이터(`sim_right`)의 **Problem 3 (행동 유형 클러스터링)**과 **Problem 4 (동작 품질 점수)**를 독립 실행 및 Demo Day 테스트셋 평가에 바로 사용할 수 있도록 정리한 폴더입니다.

## 폴더 구조

- `cluster_model.py`: 통합 군집(`J0 / J1 / J2`) 중심 기반 배정 및 Softmax 소속확률 계산
- `quality_metric.py`: 순수 물리 4축 점수(`Q1_base`) 및 군집 결합 점수(`QC2_soft_blend`) 계산
- `score_episodes.py`: 임의의 CSV 파일 또는 폴더를 입력받아 군집 + 품질 점수를 산출하는 CLI 실행기
- `artifacts/`
  - `clustering_model.json`: `J0/J1/J2` 중심 좌표 및 `RobustScaler` 고정 파라미터
  - `quality_config.json`: `[q05, q95]` 고정 정규화 파라미터 및 가중치

## Demo Day 실행 방법

```bash
# 폴더 단위 채점
python ml/sim_right/clustering_quality/score_episodes.py --input "<CSV_폴더_경로>" --output "outputs/demo_scores.csv"

# 단일 에피소드 채점
python ml/sim_right/clustering_quality/score_episodes.py --input "<episode.csv>" --output "outputs/single_score.csv"
```

## 산출 점수 정의

- **`Q1_base`** (순수 물리 4축, 0~100점):
  $$\text{Q1} = 100 \times (0.35\,u_{\text{onset}} + 0.30\,u_K + 0.20\,u_E + 0.15\,u_{\text{grip\_coord}})$$
- **`QC2_soft_blend`** (군집 Soft 소속확률 결합, 0~100점 — 최종 추천):
  $$\text{QC2} = 0.70\,\text{Q1} + 0.30\,S_{\text{cluster}}, \quad S_{\text{cluster}} = 100\,p(J_0) + 45\,p(J_1) + 10\,p(J_2)$$

## 관련 분석·보고서 경로

- 종합 PDF 보고서: `ml/outputs/sim_right/quality/Sim_Right_Clustering_Quality_Report.pdf`
- 전체 분석 스크립트: `ml/run_sim_right_clustering.py`, `ml/run_sim_right_quality_metrics.py`
