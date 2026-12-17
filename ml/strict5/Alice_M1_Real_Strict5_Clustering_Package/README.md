# Alice M1 Real (1차 왼팔) Strict5 클러스터링 & 품질 메트릭 패키지

1차 실로봇(왼팔, N=48, 성공 27 / 실패 21) 데이터에서 누수 차단 다중 게이트로 검증된 **5개 핵심 물리 피처(`Strict5`)**를 기반으로, **2단 원인 설명 클러스터링(`J0~J3` + `S0/S1/F0~F2`)**과 **무누수 순수 물리 품질 메트릭(`Strict5_Q`)**을 통합한 패키지입니다.

> 구성 형식은 `ml/outputs/sim_right/Alice_M1_Sim_Final_Clustering_Q2Plus_Package`와 동일하게 맞추어 비교·보고서 작성이 쉽도록 설계했습니다.

## 폴더 구성

```text
Alice_M1_Real_Strict5_Clustering_Package/
├── README.md
├── Alice_M1_Real_Strict5_Clustering_Report.md       # 상세 설명 보고서 (Markdown)
├── Alice_M1_Real_Strict5_Interpretation_Guide.md    # 친절한 결과 해석 가이드 (Markdown)
├── Alice_M1_Real_Strict5_Interpretation_Guide.pdf   # 공유/발표용 5쪽 별책 해석 가이드 (PDF, 분리군집 심층 포함)
├── figures/
│   ├── fig1_joint_clustering.png                    # 통합 클러스터링(Ward k=4) PCA & z-score 프로파일
│   ├── fig2_split_clustering.png                    # 실패(F0/F1/F2) · 성공(S0/S1) 분리 클러스터링
│   ├── fig3_quality_score_benchmark.png             # 무누수 Strict5_Q 분포 및 분할별 AUC 비교
│   ├── fig4_cluster_alignment_ranking.png           # 군집별 Strict5_Q 정렬 & 전체 48편 순위
│   ├── fig5_hard_episodes_profile.png               # 구조적 하드 에피소드(EP2, EP24, EP44) 프로파일
│   ├── fig6_hierarchy_and_exceptions.png            # 4단 계층 구조 & 군집 내 예외 4편 5축 히트맵
│   ├── fig7_zones_margin_and_cases.png              # 점수 4구간 실패율 · Test 8 마진 · 대표 5사례 진단
│   └── fig8_split_clusters_deep_dive.png            # 분리 군집 5종 5축 성적표 & 통합×분리 정합성 교차표
├── data/
│   ├── joint_cluster_profiles.csv                   # J0 / J1 / J2 / J3 프로파일
│   ├── split_fail_profiles.csv                      # F0 / F1 / F2 실패 3모드 프로파일
│   ├── split_success_profiles.csv                   # S0 / S1 성공 2유형 프로파일
│   ├── crosstab_joint_vs_split.csv                  # 통합 × 분리 군집 교차표
│   ├── quality_metric_benchmark.csv                 # Explore-31 적합 고정 기준 무누수 AUC 비교표
│   └── episode_strict5_clustering_results.csv       # 전체 48편 군집 · Strict5_Q · 감점 요인 진단
├── artifacts/
│   ├── strict5_clustering.joblib                    # 데모용 J0~J3 최근접 중심 배정기
│   └── strict5_quality_config.json                  # Explore-31 고정 Strict5_Q 정규화 파라미터
└── code/
    ├── run_real_strict5_clustering_package.py       # 전체 재현 & 데이터/그림 생성 코드
    ├── build_interpretation_guide.py                # 4쪽 별책 해석 가이드(MD/PDF) 생성 코드
    └── predict_real_strict5_demo.py                 # 데모용 단일/폴더 CSV 즉시 추론 CLI
```

## 핵심 결과 요약 (`Explore-31` 고정 적합 기준)

- **통합 클러스터링 (`Ward k=4`)**: `J0(정석·안정 성공 90.5%)`, `J1(완만 운반·파지 보상 성공 100%)`, `J2(접근 불안정 실패 10%)`, `J3(그립·들기 풀림 실패 9.1%)`
- **분리 클러스터링**: 성공 2유형(`S0` 12편 모두 `J0` 포함 / `S1` 13편 중 6편 `J1`, 7편 `J0`) + 실패 3모드(`F0` 극단적 접근 흔들림 / `F1` 들기 중 그립 풀림 / `F2` 복합 파지·운반·릴리스 불량)
- **순수 물리 품질 메트릭 (`Strict5_Q`, 0~100점)**: 전체 **AUC 0.931**, Explore-31 **0.924**, Held-out Confirm-17 **0.929**, Held-out Test8 **1.000**, **Cohen's d 2.24** (`성공 62.6점` vs `실패 31.5점`)
