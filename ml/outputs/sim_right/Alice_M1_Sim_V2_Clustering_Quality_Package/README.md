# Alice M1 Sim V2 Clustering & Quality Metric Package

기존 `ml/outputs/sim_right` 및 `Alice_M1_Sim_공유` 베이스라인과 신규 **4단계 물리 축(`V2_Phase4`)** 방법의 정량 비교 결과, 보고서, 시각화, 고정 추론 아티팩트를 하나로 묶은 패키지입니다.

## 폴더 구조

```text
Alice_M1_Sim_V2_Clustering_Quality_Package/
├── README.md
├── Alice_M1_Sim_V2_Clustering_Quality_Report.md     # Markdown 보고서 (이미지 링크 포함)
├── Alice_M1_Sim_V2_Clustering_Quality_Report.pdf    # 공유/제출용 4쪽 PDF 보고서
├── figures/
│   ├── fig1_clustering_before_after.png             # 클러스터링 정량 비교 + PCA + 4축 프로파일
│   ├── fig2_quality_before_after.png                # 3자 품질 메트릭 AUC & 장면 편차 비교
│   └── fig3_v2_cluster_quality_alignment.png        # 군집별 점수 정렬 + 43편 전체 순위
├── data/
│   ├── clustering_benchmark_comparison.csv          # 클러스터링 정량 비교표
│   ├── quality_benchmark_comparison.csv             # 품질 메트릭 3자 비교표
│   ├── v2_cluster_profiles_k3.csv                   # V2 k=3 군집 프로파일
│   ├── v2_cluster_profiles_k4.csv                   # V2 k=4 군집 프로파일
│   └── episode_v2_results.csv                       # 전체 43편 점수 및 감점 요인 진단
├── artifacts/
│   ├── v2_clustering_model.joblib                   # Dev-35 고정 K-Means 추론 모델
│   └── v2_quality_config.json                       # Dev-35 고정 품질 수식 파라미터
└── code/
    ├── run_sim_right_v2_clustering_quality.py       # 전체 벤치마크 재현 코드
    └── predict_sim_v2_demo.py                       # 데모용 단일/폴더 CSV 추론 CLI
```

## 핵심 개선 요약

- **클러스터링 (`V2_Phase4_KMeans`)**: 기존 `Prev6 Ward k=3` 대비 원본 공간 Silhouette `0.155 → 0.390`, Boot ARI `0.400 → 0.923`, 성공 내부 분리 Boot ARI `0.234 → 1.000`, `.predict()` 지원.
- **품질 메트릭 (`V2_Phase4_Mult`, 순수 물리 지표)**: 기존 `Prev Q2` 대비 전체 AUC `0.876 → 0.885`, Dev-35 AUC `0.843 → 0.871`, Test-8 AUC `1.000`, Scene A AUC `0.765 → 0.852 (+0.087)`, 장면 편차 `0.161 → 0.038`, 129편 증강 MAD `0.479 → 0.367`.
