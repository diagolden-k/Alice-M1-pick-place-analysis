# Alice M1 Sim Final Clustering & Q2_Plus Quality Metric Package

원래 `sim_right`의 **설명력이 가장 뛰어난 2단 클러스터링(`J0/J1/J2` + `S0/S1/F1/F0`)**을 그대로 유지하고, 품질 점수만 **2개 핵심 물리 신호(`approach_speed_maxabs`, `novel_omega_place_maxabs`)로 개량한 `Q2_Plus`**를 적용한 최종 제출/공유 패키지입니다.

## 폴더 구성

```text
Alice_M1_Sim_Final_Clustering_Q2Plus_Package/
├── README.md
├── Alice_M1_Sim_Final_Report.md                     # 상세 설명 보고서 (Markdown)
├── Alice_M1_Sim_Interpretation_Guide.md           # 클러스터링·점수 친절한 상세 해석 가이드 (Markdown)
├── Alice_M1_Sim_Interpretation_Guide.pdf          # 클러스터링·점수 친절한 상세 해석 가이드 (4쪽 PDF)
├── Alice_M1_Sim_Final_Report.pdf                    # 공유/제출용 6쪽 한국어 PDF 보고서
├── figures/
│   ├── fig1_joint_clustering.png                    # 통합 클러스터링 PCA & z-score 프로파일
│   ├── fig2_split_clustering.png                    # 실패/성공 분리 클러스터링 프로파일
│   ├── fig3_q2_plus_comparison.png                  # 품질 메트릭 단계별 개량 비교 (AUC/d/MAD)
│   ├── fig4_q2_plus_cluster_alignment_ranking.png   # 군집별 Q2_Plus 정렬 & 43편 전체 순위
│   ├── fig5_failure_hierarchy_and_j0_breakdown.png  # 실패 원인 3단 계층 & J0 내부 실패 12편 해부
│   └── fig6_q2_plus_zones_and_case_radar.png        # 점수 4구간 실패율 · Test 8 마진 · 5축 사례 분해
├── data/
│   ├── joint_cluster_profiles.csv                   # J0/J1/J2 프로파일
│   ├── split_fail_profiles.csv                      # F0/F1 프로파일
│   ├── split_success_profiles.csv                   # S0/S1 프로파일
│   ├── crosstab_joint_vs_split.csv                  # 통합×분리 교차표
│   ├── quality_q2plus_benchmark.csv                 # 품질 메트릭 정량 비교표 (Dev-35 고정)
│   └── episode_final_q2plus_results.csv             # 전체 43편 군집·점수·감점 요인 진단
├── artifacts/
│   ├── final_clustering_q2plus.joblib               # 데모용 J0/J1/J2 최근접 중심 배정기
│   └── q2_plus_config.json                          # Dev-35 고정 Q2_Plus 정규화 파라미터
└── code/
    ├── run_sim_right_final_q2plus.py                # 전체 재현 & 보고서/패키지 생성 코드
    └── predict_sim_final_demo.py                    # 데모용 단일/폴더 CSV 즉시 추론 CLI
```

## 핵심 결과 요약 (Dev-35 고정 학습 기준)

- **클러스터링**: `J0(정상·안정 56%) / J1(운반불안정·과닫힘 20%) / J2(조기이동·고충격 0%)` + 분리 군집 `S0/S1/F1/F0` (`J2 = 100% F0`, `J0 = F0 0편 & S0 100%`)
- **품질 메트릭 (`Q2_Plus`, 8피처 순수 물리)**: 전체 **AUC 0.898**, Dev-35 **0.874**, Held-out Test-8 **1.000**, Scene A **0.815 (+0.050)**, Scene B **0.949 (+0.023)**, **Cohen's d 1.77**, 129편 증강 **MAD 0.430**
- **완벽한 계층 정렬**: `J0(74.1) > J1(51.3) > J2(21.2)` 및 `S0(85.4) > S1(74.6) > F1(60.3) > F0(29.9)`
