#!/usr/bin/env python3
"""Build 5-page Korean PDF report with figures for Problem 3 (Clustering) & Problem 4 (Quality Metric).

Outputs:
  - ml/outputs/sim_right/quality/Sim_Right_Clustering_Quality_Report.pdf
"""

from __future__ import annotations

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
CLUST_DIR = ROOT / "ml" / "outputs" / "sim_right" / "clustering"
QUAL_DIR = ROOT / "ml" / "outputs" / "sim_right" / "quality"
QFIG_DIR = QUAL_DIR / "figures"
OUT_PDF = QUAL_DIR / "Sim_Right_Clustering_Quality_Report.pdf"

RL_EMERALD = colors.HexColor("#0E6251")
RL_TEAL = colors.HexColor("#148F77")
RL_MINT = colors.HexColor("#E8F6F3")
RL_SOFT = colors.HexColor("#F7FAF9")
RL_LINE = colors.HexColor("#CFD8DC")
RL_MUTED = colors.HexColor("#546E7A")
RL_DARK = colors.HexColor("#1B2631")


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
        "title": ParagraphStyle("title", parent=base["Title"], fontName=bold, fontSize=18, leading=23.5, textColor=RL_DARK, alignment=0, spaceAfter=4),
        "sub": ParagraphStyle("sub", parent=base["Normal"], fontName=reg, fontSize=9.2, leading=13, textColor=RL_MUTED, spaceAfter=8),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName=bold, fontSize=12.8, leading=16.5, textColor=RL_EMERALD, spaceBefore=7, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=bold, fontSize=10.2, leading=13.5, textColor=RL_DARK, spaceBefore=5, spaceAfter=3),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName=reg, fontSize=8.6, leading=12.8, textColor=RL_DARK, spaceAfter=3.5),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontName=reg, fontSize=8.4, leading=12.4, textColor=RL_DARK, leftIndent=10, firstLineIndent=-8, spaceAfter=2),
        "cell": ParagraphStyle("cell", parent=base["Normal"], fontName=reg, fontSize=7.4, leading=9.8, textColor=RL_DARK, alignment=1),
        "cell_l": ParagraphStyle("cell_l", parent=base["Normal"], fontName=reg, fontSize=7.4, leading=9.8, textColor=RL_DARK, alignment=0),
        "cell_b": ParagraphStyle("cell_b", parent=base["Normal"], fontName=bold, fontSize=7.4, leading=9.8, textColor=RL_EMERALD, alignment=1),
        "head": ParagraphStyle("head", parent=base["Normal"], fontName=bold, fontSize=7.5, leading=9.8, textColor=colors.white, alignment=1),
        "cap": ParagraphStyle("cap", parent=base["Normal"], fontName=reg, fontSize=7.6, leading=10.2, textColor=RL_MUTED, alignment=1, spaceBefore=2, spaceAfter=5),
        "call": ParagraphStyle("call", parent=base["Normal"], fontName=reg, fontSize=8.5, leading=12.6, textColor=RL_DARK),
    }


def make_table(headers: list[str], rows: list[list[str]], st: dict, widths: list[float], highlight_rows: set[int] | None = None) -> Table:
    data = [[Paragraph(h, st["head"]) for h in headers]]
    for r_idx, row in enumerate(rows):
        styled = []
        for c_idx, val in enumerate(row):
            if highlight_rows and r_idx in highlight_rows:
                styled.append(Paragraph(val, st["cell_b"] if c_idx > 0 else st["cell_l"]))
            else:
                styled.append(Paragraph(val, st["cell_l"] if c_idx == 0 else st["cell"]))
        data.append(styled)
    t = Table(data, colWidths=widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), RL_EMERALD),
        ("GRID", (0, 0), (-1, -1), 0.4, RL_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 3.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3.5),
    ]
    for r_idx in range(len(rows)):
        bg = RL_MINT if (highlight_rows and r_idx in highlight_rows) else (RL_SOFT if r_idx % 2 == 1 else colors.white)
        cmds.append(("BACKGROUND", (0, r_idx + 1), (-1, r_idx + 1), bg))
    t.setStyle(TableStyle(cmds))
    return t


def callout(text: str, st: dict) -> Table:
    t = Table([[Paragraph(text, st["call"])]], colWidths=[176 * mm])
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), RL_MINT),
        ("LINEBEFORE", (0, 0), (0, -1), 3.0, RL_EMERALD),
        ("TOPPADDING", (0, 0), (-1, -1), 6.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 9),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    return t


def header_footer(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setStrokeColor(RL_EMERALD)
    canvas.setLineWidth(1.2)
    canvas.line(17 * mm, h - 14 * mm, w - 17 * mm, h - 14 * mm)
    canvas.setFont("MalgunBold", 8)
    canvas.setFillColor(RL_EMERALD)
    canvas.drawString(17 * mm, h - 12 * mm, "ALICE M1  |  기계학습 팀프로젝트")
    canvas.setFont("Malgun", 8)
    canvas.setFillColor(RL_MUTED)
    canvas.drawRightString(w - 17 * mm, h - 12 * mm, "Problem 3 (Clustering) & Problem 4 (Quality Metric) 보고서")

    canvas.setStrokeColor(RL_LINE)
    canvas.setLineWidth(0.6)
    canvas.line(17 * mm, 13 * mm, w - 17 * mm, 13 * mm)
    canvas.setFont("Malgun", 7.5)
    canvas.setFillColor(RL_MUTED)
    canvas.drawString(17 * mm, 8.5 * mm, "Alice M1 2nd Sim 데이터 (원본 43편 + 증강본 129편)  |  순수 물리 기반 군집화 및 품질 점수")
    canvas.drawRightString(w - 17 * mm, 8.5 * mm, f"{doc.page:02d} / 05")
    canvas.restoreState()


def build_pdf() -> None:
    reg, bold = register_fonts()
    st = make_styles(reg, bold)

    comp = pd.read_csv(QUAL_DIR / "quality_metric_comparison.csv")
    ep_scores = pd.read_csv(QUAL_DIR / "episode_quality_scores.csv")

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=17 * mm,
        rightMargin=17 * mm,
        topMargin=20 * mm,
        bottomMargin=18 * mm,
        title="2nd Sim Clustering & Motion Quality Metric Report",
    )

    story = []

    # ═══════════════ PAGE 1: 개요 및 통합 클러스터링 ═══════════════
    story.append(Paragraph("ALICE M1  /  PROBLEM 3 & 4 REPORT", st["kicker"]))
    story.append(Paragraph("2nd Sim 행동 유형 클러스터링 및<br/>물리 기반 동작 품질 점수(Quality Metric) 비교", st["title"]))
    story.append(Paragraph("통합 vs 성공·실패 분리 클러스터링 분석 · 5가지 Quality Metric 수식 비교 · 증강본 129편 안정성 검증", st["sub"]))

    story.append(callout(
        "<b>핵심 요약:</b> 1) 라벨 없는 통합 클러스터링(Ward k=3)만으로 성공률 <b>55.6% (J0) -> 20.0% (J1) -> 0.0% (J2)</b>의 3단계 행동 유형을 분리했으며, "
        "분리 클러스터링 교차 검증 결과 <b>명확한 물리 결함 실패(F0) 10편이 100% J1·J2로 포착</b>되었습니다. "
        "2) 이를 토대로 분류기 확률 없이 설계한 5가지 순수 물리 Quality Metric 모두 <b>ROC AUC 0.867~0.873, Cohen's d 1.47~1.72, "
        "군집 단조성 100%, 증강 사본 편차(MAD) 0.5점 미만</b>을 달성했습니다.",
        st,
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("1. Problem 3 — 전체 통합 클러스터링 (All N=43, Ward k=3)", st["h1"]))
    story.append(Paragraph("6개 물리 피처(회전 상쇄율 K, 개방 기울기, 개방 대비 이동 시각, 개방 병진에너지 log, 팔꿈치-손목 협응 C, 최대 손 닫힘)에 RobustScaler + [-2.5, 2.5] 클리핑을 적용해 극단치(EP03·11)의 이상치 군집 독점을 방지했습니다.", st["body"]))
    story.append(Image(str(CLUST_DIR / "fig1_joint_clustering.png"), width=176 * mm, height=67 * mm))
    story.append(Paragraph("그림 1. 전체 43편 통합 클러스터링 PCA 2D 투영(좌) 및 군집별 표준화 피처 프로파일 히트맵(우)", st["cap"]))

    j_rows = [
        ["J0 (n=27)", "15 / 12 (55.6%)", "16 / 11", "K(+0.36) 안정, 과파지 없음(-0.20)", "정상·안정 제어형 (EP33, EP06, EP29)"],
        ["J1 (n=10)", "2 / 8 (20.0%)", "2 / 8", "K(-1.46)·협응 C(-1.22) 낮음, 과파지(+1.44)", "운반 불안정·과파지형 (EP48, EP45, EP23)"],
        ["J2 (n=6)", "0 / 6 (0.0%)", "0 / 6", "조기이동 100%(-2.34), 고충격(+1.66), 과파지(+1.61)", "조기이동·고충격 실패형 (EP50, EP34, EP46)"],
    ]
    story.append(make_table(
        ["통합 군집", "성공/실패 (성공률)", "장면 A/B", "핵심 물리 특징 (z-score)", "해석 라벨 (대표 에피소드)"],
        j_rows, st, [21*mm, 28*mm, 17*mm, 54*mm, 56*mm], highlight_rows={0, 2},
    ))

    # ═══════════════ PAGE 2: 분리 클러스터링 & 교차 분석 ═══════════════
    story.append(PageBreak())
    story.append(Paragraph("2. 성공·실패 분리 클러스터링 및 통합(A) vs 분리(B) 교차 분석", st["h1"]))
    story.append(Paragraph("통합 군집 J0에 섞인 실패 12편의 성격을 규명하기 위해 실패(N=26)와 성공(N=17)을 각각 따로 클러스터링했습니다. 실패 내부는 <b>Ward k=2 (Bootstrap ARI = 0.897)</b>로 매우 안정적인 2개 실패 메커니즘으로 갈렸습니다.", st["body"]))
    story.append(Image(str(CLUST_DIR / "fig2_split_clustering.png"), width=176 * mm, height=61 * mm))
    story.append(Paragraph("그림 2. 실패(N=26) 세부 군집 F0/F1(좌) 및 성공(N=17) 세부 군집 S0/S1(우)의 내부 표준화 피처 프로파일", st["cap"]))

    ct_rows = [
        ["J0 (정상·안정 제어형)", "0", "12", "10", "5", "27"],
        ["J1 (운반 불안정·과파지)", "4", "4", "0", "2", "10"],
        ["J2 (조기이동·고충격)", "6", "0", "0", "0", "6"],
        ["합계", "10 (결함 실패)", "16 (미세 실패)", "10 (정석 성공)", "7 (보정 성공)", "43"],
    ]
    story.append(make_table(
        ["통합 군집 \\ 분리 군집", "F0 (명확 결함 실패)", "F1 (미세·경계 실패)", "S0 (정석 성공)", "S1 (보정 성공)", "합계"],
        ct_rows, st, [44*mm, 28*mm, 28*mm, 26*mm, 26*mm, 24*mm], highlight_rows={0, 2},
    ))
    story.append(Spacer(1, 5))

    story.append(Paragraph("클러스터링 비교에서 도출된 Quality Metric 설계 근거 3가지", st["h2"]))
    story.append(Paragraph("• <b>근거 1 (명확한 실패의 100% 분리)</b>: 물리 결함이 뚜렷한 F0 10편은 라벨 없는 통합 군집에서도 J0에 단 1편도 들어가지 않고 <b>100% J1(4)·J2(6)</b>로 분리되었습니다. J0 안의 실패 12편은 전부 미세 실패(F1)입니다.", st["bullet"]))
    story.append(Paragraph("• <b>근거 2 (개방 기울기 페널티 제외)</b>: 보정 성공 군집 S1(n=7)은 평균 기울기가 <b>38.8도</b>로 실패(F0 37.7도, F1 36.4도)보다 높았으나, 높은 협응(C=0.809)과 낮은 개방 에너지(E=0.169)로 성공했습니다. 따라서 기울기를 품질 감점 항목에서 제외해야 합니다.", st["bullet"]))
    story.append(Paragraph("• <b>근거 3 (4개 단조 물리 축 확정)</b>: <b>개방 타이밍(성공 17편 전원 0% 검출)</b>, <b>회전 상쇄율 K(S0 0.679 > S1 0.634 > F1 0.626 > F0 0.548)</b>, <b>개방 에너지 E(S1 0.169, S0 0.239 < F1 0.305 < F0 0.390)</b>, <b>파지·협응</b> 4개 축만 사용합니다.", st["bullet"]))

    # ═══════════════ PAGE 3: Problem 4 — 5가지 Quality Metric 비교 ═══════════════
    story.append(PageBreak())
    story.append(Paragraph("3. Problem 4 — 5가지 순수 물리 Quality Metric 수식 설계 및 비교", st["h1"]))
    story.append(Paragraph("Demo Day 테스트 데이터에서 라벨과 분류기 확률(P_success) 없이 즉시 계산할 수 있도록, 원본 43편에서 고정된 정규화 파라미터([q05, q95] 또는 중앙값/IQR)만을 사용하는 <b>5가지 서로 다른 수학적 구조의 품질 점수(0~100점)</b>를 구현해 비교했습니다.", st["body"]))

    f_rows = [
        ["Q1 선형 4축\n(linear_4axis)", "100 * (0.35*u_onset + 0.30*u_K + 0.20*u_E + 0.15*u_grip_coord)", "가장 직관적인 가중합. 각 축 기여도를 투명하게 설명 가능."],
        ["Q2 승법 페널티\n(mult_penalty)", "100 * (0.45*u_K + 0.30*u_E + 0.25*u_gc) * (0.45 + 0.55*u_onset)", "약한 고리(Weakest-link) 반영. 조기 이동 시 전체 점수 최대 55% 감점."],
        ["Q3 로버스트 시그모이드\n(robust_sigmoid)", "100 / (1 + exp(-1.5 * (0.35*z_onset + 0.30*z_K + 0.20*z_E + 0.15*z_gc)))", "하드 클리핑 없이 매끄러운 변환. 극단 테스트값에도 순위 유지."],
        ["Q4 정석성공 거리\n(clean_distance)", "100 * exp(-0.9 * mean(max(-(x - mu_succ)/sd * dir, 0)^2))", "성공 평균에서 나쁜 방향으로 벗어난 단측 마할라노비스 거리."],
        ["Q5 |d| 비례가중\n(cohend_weighted)", "100 * Sum(w_i * u_i),  w_i = |Cohen_d_i| / Sum(|Cohen_d|)", "데이터 효과크기 비례 자동 가중합 (분류기 확률 제외)."],
    ]
    story.append(make_table(
        ["방식", "닫힌 형태 수식 (0~100점)", "설계 철학 및 특징"],
        f_rows, st, [33*mm, 83*mm, 60*mm], highlight_rows={0, 1},
    ))
    story.append(Spacer(1, 4))
    story.append(Image(str(QFIG_DIR / "fig1_metric_comparison.png"), width=176 * mm, height=62 * mm))
    story.append(Paragraph("그림 3. 5가지 Quality Metric의 전체·장면별 ROC AUC(좌) 및 성패 점수 차(Gap) vs 증강 사본 편차 MAD(우)", st["cap"]))

    m_map = {
        "Q1_linear_4axis": "Q1 선형 4축",
        "Q2_mult_penalty": "Q2 승법 페널티",
        "Q3_robust_sigmoid": "Q3 시그모이드",
        "Q4_clean_distance": "Q4 정석성공 거리",
        "Q5_cohend_weighted": "Q5 |d| 비례가중",
    }
    c_rows = []
    for _, r in comp.sort_values("metric").iterrows():
        c_rows.append([
            m_map[r["metric"]],
            f"{r['mean_succ']:.1f} / {r['mean_fail']:.1f}",
            f"+{r['gap']:.1f}",
            f"{r['cohen_d']:.2f}",
            f"{r['auc_all']:.3f}",
            f"{r['auc_scene_A']:.3f} / {r['auc_scene_B']:.3f}",
            f"{r['aug_within_mad']:.2f}점",
        ])
    story.append(make_table(
        ["방식", "성공 / 실패 평균", "점수 차(Gap)", "Cohen's d", "전체 AUC", "장면 A / B AUC", "증강 MAD"],
        c_rows, st, [30*mm, 28*mm, 22*mm, 20*mm, 20*mm, 34*mm, 22*mm], highlight_rows={0, 1},
    ))

    # ═══════════════ PAGE 4: 군집 정합성 검증 ═══════════════
    story.append(PageBreak())
    story.append(Paragraph("4. Problem 3 군집과의 정합성 검증 (점수 스펙트럼 단조성)", st["h1"]))
    story.append(Paragraph("좋은 Quality Metric은 단순히 성공/실패만 가르는 것이 아니라, <b>클러스터링이 발견한 물리적 행동 유형의 심각도 순서(J0 > J1 > J2 및 S0 > S1 > F1 > F0)</b>와 정확히 일치해야 합니다. 5가지 방식 모두 100% 단조성을 만족했습니다(Kruskal-Wallis p <= 0.0002).", st["body"]))
    story.append(Image(str(QFIG_DIR / "fig2_cluster_score_alignment.png"), width=176 * mm, height=63 * mm))
    story.append(Paragraph("그림 4. Q1 선형 4축 점수의 통합 군집(J0/J1/J2, 좌) 및 분리 군집(S0/S1/F1/F0, 우)별 분포", st["cap"]))

    cl_rows = []
    for _, r in comp.sort_values("metric").iterrows():
        cl_rows.append([
            m_map[r["metric"]],
            f"{r['J0_mean']:.1f}",
            f"{r['J1_mean']:.1f}",
            f"{r['J2_mean']:.1f}",
            f"{r['S0_mean']:.1f}",
            f"{r['S1_mean']:.1f}",
            f"{r['F1_mean']:.1f}",
            f"{r['F0_mean']:.1f}",
        ])
    story.append(make_table(
        ["방식", "J0 (정상)", "J1 (불안정)", "J2 (조기·충격)", "S0 (정석)", "S1 (보정)", "F1 (미세실패)", "F0 (결함실패)"],
        cl_rows, st, [30*mm, 20*mm, 21*mm, 23*mm, 20*mm, 20*mm, 21*mm, 21*mm], highlight_rows={0, 1},
    ))
    story.append(Spacer(1, 5))
    story.append(callout(
        "<b>방식별 추천 용도 비교:</b><br/>"
        "• <b>Q1 선형 4축 (최종 추천 — 직관성·설명력 최고)</b>: 성공 85.7점 / 미세실패(F1) 70.1점 / 결함실패(F0) 38.6점 / J2 27.3점으로 "
        "사람이 직관적으로 받아들이기 가장 자연스러운 0~100 점수대이며, 4개 세부 영역 점수를 그대로 합산해 피드백(예: '타이밍 0점, 안정성 82점')을 줄 수 있습니다.<br/>"
        "• <b>Q2 승법 페널티 (대안 — 효과크기 d=1.715 최고)</b>: 조기 이동 발생 시 점수를 강하게 깎아 성패 분리폭(+33.4점)과 효과크기가 가장 큽니다.<br/>"
        "• <b>Q4 정석성공 거리 (대안 — 최대 분리폭 +47.0점, 증강 MAD 0.21점)</b>: 정상 분포 이탈 감지에 가장 민감합니다.",
        st,
    ))

    # ═══════════════ PAGE 5: 에피소드별 점수 순위 & Demo Day 적용 ═══════════════
    story.append(PageBreak())
    story.append(Paragraph("5. 원본 43편 전체 점수 순위 및 Demo Day 제출 수식", st["h1"]))
    story.append(Image(str(QFIG_DIR / "fig3_episode_score_ranking.png"), width=176 * mm, height=60 * mm))
    story.append(Paragraph("그림 5. 원본 43편 전체의 Q1 선형 4축 품질 점수 내림차순 순위 (청록=성공, 주황=실패)", st["cap"]))

    # Show top 4, borderline 3, bottom 4 episodes
    ep_sorted = ep_scores.sort_values("Q1_linear_4axis", ascending=False).reset_index(drop=True)
    pick_idx = [0, 1, 2, 16, 17, 18, 40, 41, 42]
    e_rows = []
    for rank_i in pick_idx:
        r = ep_sorted.iloc[rank_i]
        tag = "상위(모범)" if rank_i < 3 else ("경계(미세)" if rank_i < 25 else "하위(결함)")
        lbl_s = "성공" if r["label"] == 1 else "실패"
        e_rows.append([
            f"{rank_i+1}위 / EP{int(r['episode']):02d}",
            f"{lbl_s} ({r['joint_cluster']}/{r['split_cluster']})",
            f"{r['Q1_linear_4axis']:.1f}",
            f"{r['Q2_mult_penalty']:.1f}",
            f"{r['sub_onset']:.0f}",
            f"{r['sub_cancel_K']:.0f}",
            f"{r['sub_energy_E']:.0f}",
            tag,
        ])
    story.append(make_table(
        ["순위 / EP", "라벨 (통합/분리)", "Q1 선형", "Q2 승법", "타이밍(35%)", "상쇄K(30%)", "에너지E(20%)", "구분"],
        e_rows, st, [24*mm, 28*mm, 18*mm, 18*mm, 22*mm, 22*mm, 22*mm, 22*mm], highlight_rows={0, 1, 2},
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("Demo Day 제출용 고정 수식 (Q1 선형 4축, quality_config.json)", st["h2"]))
    story.append(Paragraph("• <b>수식</b>: Q1 = 100 * (0.35 * u_onset + 0.30 * u_K + 0.20 * u_E + 0.15 * u_grip_coord)", st["bullet"]))
    story.append(Paragraph("• <b>정규화 기준 (원본 43편 고정, 테스트 시 재학습 없음)</b>: u_i = clip((x_i - q05) / (q95 - q05), 0, 1), 감점 항목(E, grasp_closure)은 1 - u_i 적용. 타이밍은 u_onset = 0.5*(1 - detected) + 0.5*u_onset_rel.", st["bullet"]))
    story.append(Paragraph("• <b>검증 완료 산출물</b>: ml/outputs/sim_right/quality/quality_config.json (고정 파라미터), episode_quality_scores.csv (43편 전체 점수), quality_metric_comparison.csv (5종 비교표).", st["bullet"]))

    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    print(f"Generated PDF: {OUT_PDF} ({OUT_PDF.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_pdf()
