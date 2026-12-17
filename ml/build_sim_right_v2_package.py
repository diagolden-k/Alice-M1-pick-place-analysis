#!/usr/bin/env python3
"""Build Markdown + PDF explanatory report, assemble clean package folder, and zip it.

Outputs:
  - ml/outputs/sim_right/Alice_M1_Sim_V2_Clustering_Quality_Package/
  - ml/outputs/sim_right/Alice_M1_Sim_V2_Clustering_Quality_Package.zip
"""

from __future__ import annotations

import shutil
import zipfile
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
V2_DIR = ROOT / "ml" / "outputs" / "sim_right" / "v2_comparison"
V2_FIG = V2_DIR / "figures"
PKG_DIR = ROOT / "ml" / "outputs" / "sim_right" / "Alice_M1_Sim_V2_Clustering_Quality_Package"
ZIP_PATH = ROOT / "ml" / "outputs" / "sim_right" / "Alice_M1_Sim_V2_Clustering_Quality_Package.zip"

RL_EMERALD = colors.HexColor("#0E6251")
RL_TEAL = colors.HexColor("#148F77")
RL_MINT = colors.HexColor("#E8F6F3")
RL_SOFT = colors.HexColor("#F7FAF9")
RL_LINE = colors.HexColor("#CFD8DC")
RL_MUTED = colors.HexColor("#546E7A")
RL_DARK = colors.HexColor("#1B2631")
RL_ORANGE = colors.HexColor("#D35400")


def register_fonts() -> tuple[str, str]:
    reg = Path(r"C:\Windows\Fonts\malgun.ttf")
    bold = Path(r"C:\Windows\Fonts\malgunbd.ttf")
    pdfmetrics.registerFont(TTFont("Malgun", str(reg)))
    if bold.exists():
        pdfmetrics.registerFont(TTFont("MalgunBold", str(bold)))
        return "Malgun", "MalgunBold"
    return "Malgun", "Malgun"


def make_styles(reg: str, bold: str) -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle("kicker", parent=base["Normal"], fontName=bold, fontSize=8.5, textColor=RL_TEAL, spaceAfter=2),
        "title": ParagraphStyle("title", parent=base["Title"], fontName=bold, fontSize=17.5, leading=22.5, textColor=RL_DARK, alignment=0, spaceAfter=4),
        "sub": ParagraphStyle("sub", parent=base["Normal"], fontName=reg, fontSize=9.0, leading=12.8, textColor=RL_MUTED, spaceAfter=8),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName=bold, fontSize=12.5, leading=16.0, textColor=RL_EMERALD, spaceBefore=7, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=bold, fontSize=10.3, leading=13.5, textColor=RL_DARK, spaceBefore=5, spaceAfter=3),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName=reg, fontSize=9.0, leading=13.4, textColor=RL_DARK, spaceAfter=4),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontName=reg, fontSize=8.8, leading=12.8, textColor=RL_DARK, leftIndent=10, firstLineIndent=-7, spaceAfter=2.5),
        "cap": ParagraphStyle("cap", parent=base["Normal"], fontName=reg, fontSize=7.8, leading=10.8, textColor=RL_MUTED, alignment=1, spaceBefore=2, spaceAfter=6),
        "box": ParagraphStyle("box", parent=base["Normal"], fontName=reg, fontSize=8.8, leading=13.0, textColor=RL_DARK),
        "tbl": ParagraphStyle("tbl", parent=base["Normal"], fontName=reg, fontSize=7.6, leading=10.0, textColor=RL_DARK),
        "tbl_b": ParagraphStyle("tbl_b", parent=base["Normal"], fontName=bold, fontSize=7.6, leading=10.0, textColor=RL_DARK),
        "tbl_h": ParagraphStyle("tbl_h", parent=base["Normal"], fontName=bold, fontSize=7.6, leading=10.0, textColor=colors.white),
    }


def make_table(headers: list[str], rows: list[list[str]], col_widths: list[float], st: dict, highlight_rows: list[int] | None = None) -> Table:
    data = [[Paragraph(h, st["tbl_h"]) for h in headers]]
    hi_set = set(highlight_rows or [])
    for r_idx, row in enumerate(rows):
        style_key = "tbl_b" if r_idx in hi_set else "tbl"
        data.append([Paragraph(str(c), st[style_key]) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), RL_EMERALD),
        ("GRID", (0, 0), (-1, -1), 0.4, RL_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
    ]
    for r_idx in range(len(rows)):
        bg = RL_MINT if r_idx in hi_set else (RL_SOFT if r_idx % 2 == 1 else colors.white)
        cmds.append(("BACKGROUND", (0, r_idx + 1), (-1, r_idx + 1), bg))
    t.setStyle(TableStyle(cmds))
    return t


def callout_box(html_text: str, st: dict, width: float = 174 * mm) -> Table:
    t = Table([[Paragraph(html_text, st["box"])]], colWidths=[width])
    t.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), RL_MINT),
            ("BOX", (0, 0), (-1, -1), 0.8, RL_TEAL),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ])
    )
    return t


def scaled_image(path: Path, max_w: float = 174 * mm, max_h: float = 68 * mm) -> Image:
    img = Image(str(path))
    iw, ih = float(img.imageWidth), float(img.imageHeight)
    scale = min(max_w / iw, max_h / ih)
    img.drawWidth = iw * scale
    img.drawHeight = ih * scale
    return img


def write_markdown_report(out_md: Path) -> None:
    md = """# Alice M1 Sim (오른팔) V2 클러스터링 & 수행 품질 메트릭 비교 보고서

**한양대학교 ERICA 2026-2 머신러닝 IC-PBL (MMT3007)**  
**주제**: 기존 `sim_right` 및 `Alice_M1_Sim_공유` 베이스라인 대비 **4단계 물리 축(`V2_Phase4`)** 개선 검증  
**작성일**: 2026. 12. 14.

---

## 1. 연구 배경 및 개선 목표

팀 분류 모델(`F_QUIET 고정형`, Dev 35편 5-fold 평균 균형 정확도 84.2%)이 확정된 상태에서, 과제 Problem 3(해석 가능한 동작 유형 클러스터링)과 Problem 4(수행 품질 평가 메트릭 0~100점)를 **데모 당일 단일 CSV 추론이 가능한 완성형 파이프라인**으로 고도화했습니다.

기존 두 가지 베이스라인에서 확인된 핵심 한계는 다음과 같습니다.

| 기존 베이스라인 | 확인된 한계점 | V2 개선 방향 |
|---|---|---|
| **팀원 `Alice_M1_Sim_공유`** (`exp15` · `exp65`) | ① 208D 관절 궤적 K-Means의 B군집이 **2편(outlier)**에 불과함<br>② 과정 점수(`process`)의 성공/실패 **AUC 0.633** (Test 8 AUC **0.312**)으로 분포가 거의 겹침 | 물리 메커니즘 기반 4축 저차원 표현으로 outlier 군집 제거 및 변별력·일관성 동시 확보 |
| **기존 `sim_right`** (`Prev6` · `Prev Q1~Q5`) | ① `rep_release_trans_energy`·`onset` 편중으로 **Scene A AUC가 0.765**에 머무름(장면 편차 0.161)<br>② 6차원 원시 피처 공간에서 `Ward k=3` **Silhouette 0.155, Boot ARI 0.400** (성공 내부 분리 Boot ARI **0.234**), 새 CSV `.predict()` 불가 | `F_QUIET`의 접근 속력(`approach_speed_maxabs`)과 전 구간 운동학 신호를 **4개 직교 물리 축**으로 통합, **Dev 35편 고정 학습** + `K-Means` 추론 고정화 |

---

## 2. 신규 `V2_Phase4` 4단계 물리 표현 설계

분류(P2)·클러스터링(P3)·품질 메트릭(P4)이 **동일한 물리 언어**로 해석되도록, 모든 에피소드를 4개의 직교 물리 축(높을수록 안정적)으로 요약합니다. 모든 중앙값·IQR·분위수(`q05`, `q50`, `q95`)는 **팀 지정 Dev 35편에만 엄격히 적합**하여 Held-out Test 8편으로의 데이터 누수를 원천 차단했습니다.

1. **Approach (접근 안정성)**: `approach_speed_maxabs` (낮을수록 안정, Scene A 단일 최고 AUC 0.864)
2. **Carry/Hold (운반·유지 안정성)**: `rep_hold_cancel` (관절 회전 상쇄율 ↑) + `cube_omega_carry_rms` (운반 중 각속도 RMS ↓)
3. **Grasp (파지 안정성)**: `grasp_max_hand_closure` (과닫힘 ↓) + `raw_closure_drop_ratio` (유지 중 닫힘 급락 ↓)
4. **Release (개방·분리 안정성)**: `log_release_trans_energy` (개방 병진에너지 ↓) + `novel_omega_place_maxabs` (놓기 최대 각속도 ↓) + `opening_palm_tilt_change_rad` (개방 중 기울기 변화 ↓) + `palm_motion_onset` (개방 완료 전 조기 이동 여부·시각)

---

## 3. Problem 3 — 클러스터링 정량 비교 및 동작 유형 해석

![클러스터링 Before vs After 비교 및 V2 4단계 프로파일](figures/fig1_clustering_before_after.png)

### 3.1 정량 비교표 (Dev-35 고정 스케일링, 원본 특징 공간 기준)

| 모델 | k | Silhouette (↑) | Boot ARI (↑) | Davies-Bouldin (↓) | Calinski-Harabasz (↑) | 최소 군집 크기 | 크기 분포 | `.predict()` |
|---|---:|---:|---:|---:|---:|---:|---|:---:|
| 팀원 `exp15` (208D PCA3, N=34) | 3 | 0.367 | 0.888 | — | — | 2 (outlier) | `[17, 15, 2]` | O |
| 기존 `Prev_6feat_Ward_k3` | 3 | 0.155 | 0.400 | 1.622 | 10.72 | 11 | `[17, 15, 11]` | X |
| 기존 `Prev_6feat_KMeans_k3` | 3 | 0.271 | 0.639 | 1.183 | 11.90 | 4 | `[31, 8, 4]` | O |
| **신규 `V2_Phase4_KMeans_k3`** | **3** | **0.390** | **0.923** | **0.966** | **31.90** | **7** | **`[24, 12, 7]`** | **O** |
| **신규 `V2_Phase4_KMeans_k4`** | **4** | **0.298** | **0.735** | **1.027** | **29.57** | **9** | **`[13, 12, 9, 9]`** | **O** |
| 기존 성공 내부 분리 (`Succ 17`) | 2 | 0.172 | 0.234 | 1.635 | 4.94 | 7 | `[10, 7]` | O |
| **신규 성공 내부 분리 (`V2 Succ 17`)** | **2** | **0.441** | **1.000** | **0.872** | **14.33** | **4** | **`[13, 4]`** | **O** |

- PCA 차원 축소로 거리를 인위적으로 압축하지 않은 **원본 물리 공간**에서 `V2_Phase4_KMeans_k3`가 기존 `sim_right` 대비 **Silhouette +0.119~+0.235, Boot ARI 0.923, CH 2.7배** 상승했습니다.
- 성공 내부 분리(N=17)는 기존 **Boot ARI 0.234 → 1.000**으로 50회 부트스트랩에서 100% 일관된 재현성을 확보했습니다.

### 3.2 `V2_Phase4` k=4 동작 유형 해석 (인간 친화 라벨 & 근거)

| 군집 | 라벨 (Human-Readable) | 편수 | 성공률 | 4단계 평균 z-score (접근 / 운반 / 파지 / 개방) | 대표 에피소드 |
|---|---|---:|---:|---|---|
| **V0** | 안정 접근 · 정석 파지형 | 12 | **66.7%** (8/12) | `+1.39 / +0.48 / +0.50 / +0.06` | EP27, EP24, EP18 |
| **V1** | 보통 · 경계 동작형 | 13 | **46.2%** (6/13) | `-0.01 / +0.17 / +0.10 / +0.05` | EP36, EP29, EP15 |
| **V2** | 운반 · 파지 붕괴형 | 9 | **22.2%** (2/9) | `+0.36 / -1.04 / -1.46 / -0.65` | EP45, EP34, EP14 |
| **V3** | 과속 접근 · 고충격 개방형 | 9 | **11.1%** (1/9) | `-2.05 / -0.93 / -0.55 / -1.24` | EP46, EP52, EP35 |

> **해석 근거**: 단순히 성공/실패를 둘로 나누는 것이 아니라, **“접근은 양호했으나 운반·파지에서 무너진 실패(V2)”**와 **“접근 과속 + 개방 충격이 겹친 복합 결함(V3)”**을 명확히 구분합니다.

---

## 4. Problem 4 — 수행 품질 메트릭 (`V2_Phase4_Mult`) 설계 및 검증

### 4.1 최종 제안 수식 (0~100점, 분류기 확률 미사용 순수 물리 지표)

$$\\text{Score}_{V2} = 100 \\times \\bigl(0.20\\,u_{\\text{approach}} + 0.30\\,u_{\\text{carry}} + 0.20\\,u_{\\text{grasp}} + 0.30\\,u_{\\text{release}}\\bigr) \\times \\bigl(0.45 + 0.55\\,u_{\\text{onset}}\\bigr)$$

- 각 $u_i \\in [0, 1]$는 Dev 35편의 5~95백분위 고정 기준으로 정규화된 단계별 점수(1=최상, 0=최하)입니다.
- 곱셈 게이트 $(0.45 + 0.55\\,u_{\\text{onset}})$는 **손이 완전히 열리기 전에 팔을 미리 움직이는 치명적 결함**이 발생하면 전체 점수를 최대 55% 감점하는 물리적 약점(weakest-link) 반영 구조입니다.
- 총점과 함께 **4개 축 세부 점수 + 가장 낮은 감점 요인 2개**를 함께 출력하여 직관적 진단을 제공합니다.

![Quality Metric 3자 비교](figures/fig2_quality_before_after.png)

### 4.2 정량 비교표 (전체 Dev-35 고정 학습 기준)

| 메트릭 | 전체 AUC (43) | Dev 35 AUC | Test 8 AUC | Scene A AUC | Scene B AUC | 최약 장면 AUC (↑) | 장면 편차 `|A−B|` (↓) | 군집 단조성 | 증강 MAD (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|---:|
| 팀원 `Team_Process` | 0.633 | 0.682 | 0.312 | 0.691 | 0.603 | 0.603 | 0.088 | False | — |
| 팀원 `Team_Euclid` | 0.661 | 0.654 | 0.625 | 0.642 | 0.658 | 0.642 | 0.016 | True | — |
| 기존 `Prev_Q1_Linear` | 0.876 | 0.846 | 1.000 | 0.753 | 0.926 | 0.753 | 0.173 | True | 0.468 |
| 기존 `Prev_Q2_Mult` | 0.876 | 0.843 | 1.000 | 0.765 | 0.926 | 0.765 | 0.161 | True | 0.479 |
| 신규 `V2_Equal4_Linear` | 0.857 | 0.843 | 1.000 | **0.864** | 0.853 | **0.853** | **0.011** | True | **0.342** |
| **신규 `V2_Phase4_Mult`** | **0.885** | **0.871** | **1.000** | **0.852** | **0.890** | **0.852** | **0.038** | **True** | **0.367** |

- **도메인 일반화 대폭 개선**: 기존 `Prev_Q2_Mult`의 약점이던 **Scene A AUC가 `0.765 → 0.852` (+0.087)**로 상승했고, **장면 간 편차가 `0.161 → 0.038`로 4.2배 감소**했습니다.
- **무누수 Test 8 검증**: Dev 35편에만 기준값을 고정하고 평가한 Held-out Test 8편에서 성공 4편(`EP21 93.1`, `EP15 83.5`, `EP12 77.3`, `EP30 68.7`)과 실패 4편(`EP26 62.6`, `EP16 45.9`, `EP25 41.2`, `EP38 29.0`)을 **AUC 1.000**으로 완벽 분리했습니다.
- **증강 강건성**: 129편 증강 사본 간 평균편차(MAD)가 **`0.479 → 0.367` (23.4% 개선)**으로 노이즈에 더 안정적입니다.

---

## 5. 군집-품질 정합성 및 대표 에피소드 사례 분석

![V2 군집별 품질 점수 정렬 및 전체 43편 순위](figures/fig3_v2_cluster_quality_alignment.png)

| 사례 구분 | 에피소드 | 실제 결과 | V2 군집 | 기존 Q2 | **신규 V2** | 상위 감점 요인 진단 | 해석 |
|---|---|---|---|---:|---:|---|---|
| 최상 정석 성공 | **EP21** (Test 8) | 성공 | V0 | 93.91 | **93.13** | 개방(88), 운반(91) | 전 구간 88~100점의 교과서적 수행 |
| 최상 정석 성공 | **EP07** (Dev 35) | 성공 | V0 | 88.43 | **91.44** | 개방(85), 운반(87) | 파지 100점, 접근 98.1점 |
| 아슬아슬한 성공 | **EP52** (Dev 35) | 성공 | V3 | 82.56 | **51.05** | 파지불안정(40), 개방충격(44) | 기존 Q2는 82.6점으로 과대평가했으나 V2가 위험 과정 정확 포착 |
| 아슬아슬한 성공 | **EP49** (Dev 35) | 성공 | V2 | 66.89 | **55.84** | 파지불안정(7), 운반불안정(51) | 팀원 보고서에서도 지목된 거친 성공 사례와 일치 |
| 최악 복합 실패 | **EP51** (Dev 35) | 실패 | V3 | 5.87 | **6.62** | 조기이동개방(0), 파지불안정(3) | 접근과속(4)까지 겹친 최하위 수행 |

---

## 6. 데모 실행 방법

패키지 안의 `code/predict_sim_v2_demo.py`를 사용하면 Dev 35편에 고정된 모델(`artifacts/v2_clustering_model.joblib`, `artifacts/v2_quality_config.json`)로 **재학습 없이** 미지의 테스트 CSV 1편 또는 폴더 전체를 즉시 평가할 수 있습니다.

```bash
# 단일 에피소드 CSV 추론
python code/predict_sim_v2_demo.py --csv path/to/test_episode.csv --artifacts artifacts

# 폴더 전체 일괄 추론 및 CSV 저장
python code/predict_sim_v2_demo.py --dir path/to/test_folder --artifacts artifacts --out demo_results.csv
```
"""
    out_md.write_text(md, encoding="utf-8")


def write_pdf_report(out_pdf: Path) -> None:
    reg, bold = register_fonts()
    st = make_styles(reg, bold)

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=16 * mm,
        title="Alice M1 Sim V2 Clustering & Quality Metric Report",
    )
    story = []

    # ── PAGE 1: Executive Summary & Motivation ──
    story.append(Paragraph("2026 Fall MMT3007 Machine Learning IC-PBL  ·  Alice M1 Sim (Right Arm)", st["kicker"]))
    story.append(Paragraph("V2 4단계 물리 축 클러스터링 & 수행 품질 메트릭 비교 보고서", st["title"]))
    story.append(Paragraph("기존 sim_right 및 Alice_M1_Sim_공유 대비 정량 개선 검증  |  Dev 35편 고정 학습 · Test 8편 무누수 평가", st["sub"]))

    story.append(
        callout_box(
            "<b>핵심 결론 (Before → After)</b><br/>"
            "• <b>클러스터링 (Problem 3)</b>: 기존 6피처 Ward(k=3) 대비 원본 공간 <b>Silhouette 0.155 → 0.390 (+0.235)</b>, "
            "<b>Boot ARI 0.400 → 0.923</b>, Calinski-Harabasz <b>2.7배 향상</b>. 성공 내부 분리 Boot ARI <b>0.234 → 1.000</b>. "
            "K-Means 기반으로 데모 테스트 CSV 1편에 대한 즉시 <code>.predict()</code> 지원.<br/>"
            "• <b>품질 메트릭 (Problem 4)</b>: 분류기 확률 미사용 순수 물리 지표 <code>V2_Phase4_Mult</code>가 "
            "전체 <b>AUC 0.876 → 0.885</b>, <b>Dev 35 AUC 0.843 → 0.871</b>, <b>Test 8 AUC 1.000</b> 달성. "
            "기존 최대 약점이던 <b>Scene A AUC 0.765 → 0.852 (+0.087)</b>, 장면 편차 <b>0.161 → 0.038 (4.2배 감소)</b>, "
            "129편 증강 안정성(MAD) <b>0.479 → 0.367 (23.4% 개선)</b>.",
            st,
        )
    )
    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph("1. 기존 베이스라인 한계 진단 및 V2 개선 전략", st["h1"]))
    story.append(
        Paragraph(
            "팀 분류기(F_QUIET 고정형, Dev 35 5-fold BA 84.2%)가 확정됨에 따라, 기존 <b>sim_right</b> 흔적과 "
            "팀원분 <b>Alice_M1_Sim_공유</b>의 클러스터링·품질 점수를 동일 기준(Dev 35편 고정 적합)으로 감사하고 "
            "한계를 해결하는 4단계 물리 축 통합 모델(<b>V2_Phase4</b>)을 설계했습니다.",
            st["body"],
        )
    )
    story.append(
        make_table(
            ["비교 대상", "기존 방식 및 한계", "신규 V2_Phase4 개선점"],
            [
                [
                    "팀원 공유본\n(exp15 · exp65)",
                    "• 208D 관절 궤적 K-Means의 B군집이 2편(outlier)\n• 과정 점수(process) AUC 0.633, Test 8 AUC 0.312",
                    "• 물리 4축 저차원 표현으로 outlier 군집 제거(최소 7~9편)\n• 순수 물리 품질 점수 AUC 0.885, Test 8 AUC 1.000",
                ],
                [
                    "기존 sim_right\n(Prev6 · Q1~Q5)",
                    "• release 에너지·onset 편중 → Scene A AUC 0.765 (편차 0.161)\n• Ward k=3 Sil 0.155, 성공 분리 Boot ARI 0.234, .predict() 불가",
                    "• F_QUIET 접근 속력 + 전 구간 운동학 4축 통합\n• Scene A AUC 0.852 (편차 0.038), K-Means 즉시 추론",
                ],
            ],
            [30 * mm, 72 * mm, 72 * mm],
            st,
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("2. 신규 V2_Phase4 4단계 물리 축 구성 (Dev 35편 고정 정규화)", st["h1"]))
    story.append(
        make_table(
            ["물리 축", "포함 피처 (높을수록 안정 방향)", "물리적 의미 및 선정 근거"],
            [
                ["1. Approach (접근)", "approach_speed_maxabs (↓)", "F_QUIET 핵심 신호. Scene A 단일 최고 AUC 0.864"],
                ["2. Carry/Hold (운반)", "rep_hold_cancel (↑) + cube_omega_carry_rms (↓)", "운반 중 관절 회전 상쇄 및 손바닥 각속도 안정성"],
                ["3. Grasp (파지)", "grasp_max_hand_closure (↓) + raw_closure_drop_ratio (↓)", "과도한 손 닫힘 및 유지 중 파지 급락 방지"],
                ["4. Release (개방)", "log_release_trans_energy (↓) + novel_omega_place_maxabs (↓)\n+ opening_palm_tilt_change_rad (↓) + onset 게이트", "개방 시 병진 충격·회전·기울기 및 조기 이동 이탈 통합"],
            ],
            [32 * mm, 72 * mm, 70 * mm],
            st,
        )
    )

    # ── PAGE 2: Problem 3 Clustering Comparison ──
    story.append(PageBreak())
    story.append(Paragraph("3. Problem 3 — 클러스터링 정량 비교 및 동작 유형 해석", st["h1"]))
    story.append(scaled_image(V2_FIG / "fig1_clustering_before_after.png", max_w=174 * mm, max_h=64 * mm))
    story.append(Paragraph("그림 1. (A) 원본 공간 정량 비교 (B) V2 Phase4 k=4 PCA 분포 (C) 4단계 물리 축 z-score 프로파일", st["cap"]))

    story.append(Paragraph("3.1 베이스라인 대비 정량 성능 비교 (원본 특징 공간, Dev-35 스케일링)", st["h2"]))
    story.append(
        make_table(
            ["모델", "k", "Sil (↑)", "Boot ARI (↑)", "DBI (↓)", "CH (↑)", "최소 크기", "크기 분포", "예측"],
            [
                ["팀원 exp15 (N=34)", "3", "0.367", "0.888", "—", "—", "2", "[17, 15, 2]", "O"],
                ["기존 Prev6 Ward", "3", "0.155", "0.400", "1.622", "10.72", "11", "[17, 15, 11]", "X"],
                ["기존 Prev6 KMeans", "3", "0.271", "0.639", "1.183", "11.90", "4", "[31, 8, 4]", "O"],
                ["신규 V2 Phase4 KMeans", "3", "0.390", "0.923", "0.966", "31.90", "7", "[24, 12, 7]", "O"],
                ["신규 V2 Phase4 KMeans", "4", "0.298", "0.735", "1.027", "29.57", "9", "[13, 12, 9, 9]", "O"],
                ["기존 성공 내부 분리(17)", "2", "0.172", "0.234", "1.635", "4.94", "7", "[10, 7]", "O"],
                ["신규 성공 내부 분리(17)", "2", "0.441", "1.000", "0.872", "14.33", "4", "[13, 4]", "O"],
            ],
            [40 * mm, 9 * mm, 15 * mm, 21 * mm, 16 * mm, 16 * mm, 16 * mm, 29 * mm, 12 * mm],
            st,
            highlight_rows=[3, 4, 6],
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("3.2 V2_Phase4 k=4 군집의 인간 친화 라벨 및 물리적 근거", st["h2"]))
    story.append(
        make_table(
            ["군집", "해석 라벨", "편수", "성공률", "접근 / 운반 / 파지 / 개방 (z)", "대표 에피소드"],
            [
                ["V0", "안정 접근 · 정석 파지형", "12", "66.7%", "+1.39 / +0.48 / +0.50 / +0.06", "EP27, EP24, EP18"],
                ["V1", "보통 · 경계 동작형", "13", "46.2%", "-0.01 / +0.17 / +0.10 / +0.05", "EP36, EP29, EP15"],
                ["V2", "운반 · 파지 붕괴형", "9", "22.2%", "+0.36 / -1.04 / -1.46 / -0.65", "EP45, EP34, EP14"],
                ["V3", "과속 접근 · 고충격 개방형", "9", "11.1%", "-2.05 / -0.93 / -0.55 / -1.24", "EP46, EP52, EP35"],
            ],
            [13 * mm, 42 * mm, 12 * mm, 16 * mm, 55 * mm, 36 * mm],
            st,
            highlight_rows=[0],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(
        Paragraph(
            "• <b>정당화</b>: k=3은 정량 지표(Sil 0.390, Boot ARI 0.923)가 최고이며, k=4는 균형 크기([13, 12, 9, 9])로 "
            "성공률 계단(66.7% → 46.2% → 22.2% → 11.1%)과 실패 원인(V2 운반·파지 붕괴 vs V3 접근과속·개방충격)을 가장 선명히 구분합니다.",
            st["body"],
        )
    )

    # ── PAGE 3: Problem 4 Quality Metric Comparison ──
    story.append(PageBreak())
    story.append(Paragraph("4. Problem 4 — 수행 품질 메트릭 (V2_Phase4_Mult) 설계 및 검증", st["h1"]))
    story.append(
        callout_box(
            "<b>최종 제안 수식 (0~100점 · 분류기 확률 미사용 순수 물리 공식)</b><br/>"
            "Score = 100 × (0.20·u_approach + 0.30·u_carry + 0.20·u_grasp + 0.30·u_release) × (0.45 + 0.55·u_onset)<br/>"
            "<font size='8' color='#546E7A'>※ 모든 정규화 분위수(q05, q95)는 Dev 35편에 고정. 조기 이동 개방 결함 시 최대 55% 승법 감점.</font>",
            st,
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(scaled_image(V2_FIG / "fig2_quality_before_after.png", max_w=174 * mm, max_h=65 * mm))
    story.append(Paragraph("그림 2. (A) 3자 품질 메트릭 ROC AUC 비교 (B) 최약 장면 AUC 및 장면 간 편차 |A − B|", st["cap"]))

    story.append(Paragraph("4.1 3자 품질 메트릭 정량 비교표 (전부 Dev 35편 고정 학습 기준)", st["h2"]))
    story.append(
        make_table(
            ["메트릭", "전체 AUC", "Dev 35", "Test 8", "Scene A", "Scene B", "최약(↑)", "편차(↓)", "단조성", "증강MAD(↓)"],
            [
                ["팀원 Process", "0.633", "0.682", "0.312", "0.691", "0.603", "0.603", "0.088", "False", "—"],
                ["팀원 Euclid", "0.661", "0.654", "0.625", "0.642", "0.658", "0.642", "0.016", "True", "—"],
                ["기존 Q1 Linear", "0.876", "0.846", "1.000", "0.753", "0.926", "0.753", "0.173", "True", "0.468"],
                ["기존 Q2 Mult", "0.876", "0.843", "1.000", "0.765", "0.926", "0.765", "0.161", "True", "0.479"],
                ["신규 V2 Equal4", "0.857", "0.843", "1.000", "0.864", "0.853", "0.853", "0.011", "True", "0.342"],
                ["신규 V2 Phase4 Mult", "0.885", "0.871", "1.000", "0.852", "0.890", "0.852", "0.038", "True", "0.367"],
            ],
            [33 * mm, 15 * mm, 14 * mm, 14 * mm, 15 * mm, 15 * mm, 15 * mm, 15 * mm, 14 * mm, 24 * mm],
            st,
            highlight_rows=[5],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("• <b>Scene A 약점 해소</b>: 기존 Q2 대비 Scene A AUC가 <b>+0.087</b> 상승하여 두 장면 모두 0.85 이상 균형 확보.", st["bullet"]))
    story.append(Paragraph("• <b>무누수 검증</b>: Dev 35편 기준값만으로 Held-out Test 8편(성공 4 vs 실패 4)을 <b>AUC 1.000</b>으로 완벽 분리.", st["bullet"]))
    story.append(Paragraph("• <b>증강 강건성</b>: 129편 증강 사본 내 평균편차(MAD) <b>0.367점</b>으로 기존(0.479점) 대비 23.4% 더 안정적.", st["bullet"]))

    # ── PAGE 4: Cluster-Quality Alignment & Case Studies ──
    story.append(PageBreak())
    story.append(Paragraph("5. 군집-품질 정합성 및 에피소드 진단 사례", st["h1"]))
    story.append(scaled_image(V2_FIG / "fig3_v2_cluster_quality_alignment.png", max_w=174 * mm, max_h=65 * mm))
    story.append(Paragraph("그림 3. (A) V2 군집별 품질 점수 단조 정렬 (B) 전체 43편 점수 순위 (빗금 = Held-out Test 8)", st["cap"]))

    story.append(Paragraph("5.1 대표 에피소드별 기존 Q2 vs 신규 V2 진단 비교", st["h2"]))
    story.append(
        make_table(
            ["구분", "에피소드", "결과", "군집", "기존 Q2", "신규 V2", "상위 감점 요인 2개 및 해석"],
            [
                ["정석 성공", "EP21 (Test8)", "성공", "V0", "93.91", "93.13", "개방(88), 운반(91) · 전 구간 교과서적 안정"],
                ["정석 성공", "EP07 (Dev35)", "성공", "V0", "88.43", "91.44", "개방(85), 운반(87) · 파지 100점, 접근 98.1점"],
                ["거친 성공", "EP52 (Dev35)", "성공", "V3", "82.56", "51.05", "파지불안정(40), 개방충격(44) · 기존 Q2 과대평가 교정"],
                ["거친 성공", "EP49 (Dev35)", "성공", "V2", "66.89", "55.84", "파지불안정(7), 운반불안정(51) · 팀원 메모와 일치"],
                ["복합 실패", "EP51 (Dev35)", "실패", "V3", "5.87", "6.62", "조기이동개방(0), 파지불안정(3) · 접근과속(4) 동반"],
            ],
            [18 * mm, 24 * mm, 12 * mm, 12 * mm, 15 * mm, 15 * mm, 78 * mm],
            st,
            highlight_rows=[2, 3],
        )
    )
    story.append(Spacer(1, 5 * mm))

    story.append(Paragraph("6. 패키지 구성 및 데모 당일 실행 안내", st["h1"]))
    story.append(
        callout_box(
            "<b>패키지 폴더 구성 (Alice_M1_Sim_V2_Clustering_Quality_Package)</b><br/>"
            "• <code>Alice_M1_Sim_V2_Clustering_Quality_Report.pdf / .md</code> : 본 보고서 (PDF & Markdown)<br/>"
            "• <code>figures/</code> : 비교 시각화 3종 (fig1 ~ fig3, 220 DPI)<br/>"
            "• <code>data/</code> : 클러스터링·품질 정량 비교표 및 43편 전체 진단 결과 CSV<br/>"
            "• <code>artifacts/</code> : Dev-35 고정 추론 모델 (<code>v2_clustering_model.joblib</code>, <code>v2_quality_config.json</code>)<br/>"
            "• <code>code/</code> : 재현 벤치마크 스크립트 및 데모용 단일 CSV 추론 CLI (<code>predict_sim_v2_demo.py</code>)",
            st,
        )
    )

    doc.build(story)


def write_readme(out_readme: Path) -> None:
    text = """# Alice M1 Sim V2 Clustering & Quality Metric Package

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
"""
    out_readme.write_text(text, encoding="utf-8")


def build_package() -> None:
    if PKG_DIR.exists():
        shutil.rmtree(PKG_DIR)
    for sub in ("figures", "data", "artifacts", "code"):
        (PKG_DIR / sub).mkdir(parents=True, exist_ok=True)

    # Copy figures
    for p in sorted(V2_FIG.glob("*.png")):
        shutil.copy2(p, PKG_DIR / "figures" / p.name)

    # Copy data CSVs
    for name in (
        "clustering_benchmark_comparison.csv",
        "quality_benchmark_comparison.csv",
        "v2_cluster_profiles_k3.csv",
        "v2_cluster_profiles_k4.csv",
        "episode_v2_results.csv",
    ):
        shutil.copy2(V2_DIR / name, PKG_DIR / "data" / name)

    # Copy artifacts
    for name in ("v2_clustering_model.joblib", "v2_quality_config.json"):
        shutil.copy2(V2_DIR / name, PKG_DIR / "artifacts" / name)

    # Copy code
    for name in ("run_sim_right_v2_clustering_quality.py", "predict_sim_v2_demo.py"):
        shutil.copy2(ROOT / "ml" / name, PKG_DIR / "code" / name)

    # Generate README, Markdown report, and PDF report
    write_readme(PKG_DIR / "README.md")
    write_markdown_report(PKG_DIR / "Alice_M1_Sim_V2_Clustering_Quality_Report.md")
    write_pdf_report(PKG_DIR / "Alice_M1_Sim_V2_Clustering_Quality_Report.pdf")

    # Create ZIP archive
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(PKG_DIR.rglob("*")):
            if file_path.is_file():
                arcname = f"{PKG_DIR.name}/{file_path.relative_to(PKG_DIR).as_posix()}"
                zf.write(file_path, arcname=arcname)

    print(f"Built package folder: {PKG_DIR}")
    print(f"Built ZIP archive:    {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024:.1f} KB)")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        print(f"Total files in ZIP:   {len(zf.namelist())}")
        for name in zf.namelist():
            print("  -", name)


if __name__ == "__main__":
    build_package()
