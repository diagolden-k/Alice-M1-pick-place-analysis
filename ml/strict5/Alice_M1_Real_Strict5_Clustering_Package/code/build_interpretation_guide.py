#!/usr/bin/env python3
"""Build 5-page Korean Interpretation Guide (MD + PDF + 3 figures) with Deep-Dive Split Clustering Analysis."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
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

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

PKG = Path(__file__).resolve().parents[1]
DATA_DIR = PKG / "data"
FIG_DIR = PKG / "figures"

EMERALD = "#0E6251"
TEAL = "#148F77"
ORANGE = "#D35400"
AMBER = "#F39C12"
SLATE = "#2C3E50"
BLUE = "#2980B9"
RED = "#C0392B"

RL_EMERALD = colors.HexColor("#0E6251")
RL_TEAL = colors.HexColor("#148F77")
RL_MINT = colors.HexColor("#E8F8F5")
RL_SOFT = colors.HexColor("#F4F6F7")
RL_DARK = colors.HexColor("#1B2631")
RL_MUTED = colors.HexColor("#5D6D7E")
RL_LINE = colors.HexColor("#D5DBDB")
RL_AMBER_BG = colors.HexColor("#FEF5E7")
RL_AMBER_BD = colors.HexColor("#D35400")

UCOLS = [
    "u_approach_track_err_std",
    "u_novel_finger_sync_at_grasplift_mean",
    "u_novel_lift_closure_slope",
    "u_carry_right_vy_mean",
    "u_novel_post_release_omega_max",
]
AXIS_LABELS_2L = ["접근\n안정", "파지\n적응도", "들기\n그립유지", "우측\n운반추진", "개방후퇴\n회전"]
AXIS_LABELS_1L = ["접근 안정", "파지 적응도", "들기 그립유지", "우측 운반추진", "개방후퇴 회전"]


def build_guide_figures(df: pd.DataFrame) -> None:
    # ── Fig 6: 4-Tier Hierarchy (J2 -> J3 -> J1 -> J0) & 4 Boundary/Exception Episodes Heatmap ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.6), gridspec_kw={"width_ratios": [1.05, 1.25]})

    j_keys = ["J2", "J3", "J1", "J0"]
    tiers = [
        "J2\n접근 불안정 실패형\n(초반 흔들림 1순위)",
        "J3\n그립·들기 풀림형\n(파지/상승 실패 2순위)",
        "J1\n완만 운반·보상 성공\n(제2 성공 전략)",
        "J0\n정석·안정 성공형\n(주력 모범 동작)",
    ]
    fail_cnts = [int(((df["joint_cluster"] == k) & (df["label"] == 0)).sum()) for k in j_keys]
    succ_cnts = [int(((df["joint_cluster"] == k) & (df["label"] == 1)).sum()) for k in j_keys]
    mean_qs = [float(df.loc[df["joint_cluster"] == k, "Strict5_Q"].mean()) for k in j_keys]

    ypos = np.arange(4)
    ax1.barh(ypos, fail_cnts, color=ORANGE, alpha=0.86, height=0.54, label="실패 (Fail)")
    ax1.barh(ypos, succ_cnts, left=fail_cnts, color=TEAL, alpha=0.88, height=0.54, label="성공 (Success)")
    for i, (fc, sc_n, mq) in enumerate(zip(fail_cnts, succ_cnts, mean_qs)):
        tot = fc + sc_n
        sr = 100.0 * sc_n / tot
        ax1.text(tot + 0.5, i, f"n={tot} (성공 {sr:.0f}%)\n평균 {mq:.1f}점", va="center", fontsize=8.0, fontweight="bold", color=SLATE)
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(tiers, fontsize=8.1)
    ax1.set_xlim(0, 28.5)
    ax1.set_xlabel("에피소드 수 (편)", fontsize=9)
    ax1.set_title("A. 동작·실패 원인의 4단 계층 구조 (J2·J3 → J1·J0)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0)

    ex_eps = [13, 44, 24, 2]
    ex_tags = {
        13: "EP13 (50.7점) [J0 내 숨은결함 실패]",
        44: "EP44 (67.7점) [J0 내 외부접촉 실패]",
        24: "EP24 (33.9점) [J2 내 거친접근 성공]",
        2: "EP02 (30.0점) [J3 내 그립불량 성공]",
    }
    mat_rows, ylabels = [], []
    for ep_id in ex_eps:
        r = df[df["episode"] == ep_id].iloc[0]
        mat_rows.append([float(r[c]) * 100.0 for c in UCOLS])
        ylabels.append(ex_tags[ep_id])
    mat = np.array(mat_rows, dtype=float)

    im = ax2.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(AXIS_LABELS_2L, fontsize=8.0)
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(ylabels, fontsize=7.9)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "white" if val < 28 else "#1B2631"
            ax2.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color=txt_c)
    ax2.axhline(1.5, color="#1B2631", ls="--", lw=1.6)
    ax2.set_title("B. 군집 내 예외 4편 해부: J0 실패(상단 2) vs J2·J3 거친 성공(하단 2)", fontsize=9.4, fontweight="bold", color=EMERALD)
    fig.colorbar(im, ax=ax2, fraction=0.038, pad=0.02, label="세부 점수 (0-100)")
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig6_hierarchy_and_exceptions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 8 (NEW): Split Clusters Deep Dive (5-Axis Scorecard Heatmap + Joint×Split Crosstab) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.5), gridspec_kw={"width_ratios": [1.28, 1.0]})

    sp_order = ["S0", "S1", "F1", "F0", "F2"]
    sp_labels = [
        "S0 정석 고안정 성공 (n=12, 평균 74.0점)",
        "S1 완만 운반·보상 성공 (n=15, 평균 53.5점)",
        "F1 들기 중 그립풀림 실패 (n=7, 평균 43.6점)",
        "F0 극단 접근흔들림 실패 (n=3, 평균 27.1점)",
        "F2 복합 파지·운반·개방 불량 (n=11, 평균 25.1점)",
    ]
    sp_mat = []
    for sc_code in sp_order:
        sub = df[df["split_cluster"] == sc_code]
        sp_mat.append([float(sub[c].mean() * 100.0) for c in UCOLS])
    sp_mat = np.array(sp_mat, dtype=float)

    im1 = ax1.imshow(sp_mat, cmap="RdYlGn", vmin=0, vmax=90, aspect="auto")
    ax1.set_xticks(range(5))
    ax1.set_xticklabels(AXIS_LABELS_2L, fontsize=8.1)
    ax1.set_yticks(range(5))
    ax1.set_yticklabels(sp_labels, fontsize=8.0, fontweight="bold")
    for i in range(sp_mat.shape[0]):
        for j in range(sp_mat.shape[1]):
            val = sp_mat[i, j]
            txt_c = "white" if val < 25 else "#1B2631"
            ax1.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=8.3, fontweight="bold", color=txt_c)
    ax1.axhline(1.5, color="#1B2631", ls="--", lw=1.8)
    ax1.set_title("A. 분리 군집 5종의 5축 세부 성적표 (0~100점 평균)", fontsize=9.6, fontweight="bold", color=EMERALD)
    fig.colorbar(im1, ax=ax1, fraction=0.036, pad=0.02, label="축별 평균 점수")

    # Panel B: Crosstab Heatmap (J0..J3 x S0, S1, F1, F2, F0)
    j_rows = ["J0", "J1", "J2", "J3"]
    j_row_lbls = ["J0 정석성공 (21)", "J1 보상성공 (6)", "J2 접근실패 (10)", "J3 그립실패 (11)"]
    c_cols = ["S0", "S1", "F1", "F2", "F0"]
    c_col_lbls = ["S0\n정석성공\n(12)", "S1\n보상성공\n(15)", "F1\n들기풀림\n(7)", "F2\n복합불량\n(11)", "F0\n극단접근\n(3)"]
    ct_mat = np.zeros((4, 5), dtype=int)
    for r_i, jc in enumerate(j_rows):
        for c_i, sc_code in enumerate(c_cols):
            ct_mat[r_i, c_i] = int(((df["joint_cluster"] == jc) & (df["split_cluster"] == sc_code)).sum())

    im2 = ax2.imshow(ct_mat, cmap="YlGnBu", vmin=0, vmax=12, aspect="auto")
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(c_col_lbls, fontsize=7.8)
    ax2.set_yticks(range(4))
    ax2.set_yticklabels(j_row_lbls, fontsize=8.1, fontweight="bold")
    for r_i in range(4):
        for c_i in range(5):
            v = ct_mat[r_i, c_i]
            tc = "white" if v >= 7 else ("#95A5A6" if v == 0 else "#1B2631")
            ax2.text(c_i, r_i, f"{v}편", ha="center", va="center", fontsize=8.5, fontweight="bold", color=tc)
    ax2.axvline(1.5, color=RED, ls="--", lw=1.6)
    ax2.axhline(1.5, color=RED, ls="--", lw=1.6)
    ax2.set_title("B. 통합(J0~J3) × 분리(S0~F0) 정합성 교차표", fontsize=9.6, fontweight="bold", color=EMERALD)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig8_split_clusters_deep_dive.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 7: 4-Zone Failure Risk, Test-8 Margin (+14.0) & 5 Representative Cases ──
    fig = plt.figure(figsize=(13.0, 5.1))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.08, 1.25], height_ratios=[1.35, 0.75], hspace=0.44, wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax_t8 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[:, 1])

    s_q = df["Strict5_Q"].to_numpy(float)
    y = df["label"].to_numpy(int)
    bins = [
        (0, 30, "0~30점\n치명적 붕괴"),
        (30, 50, "30~50점\n결함 경고"),
        (50, 65, "50~65점\n보상·경계"),
        (65, 101, "65~100점\n안정·정석"),
    ]
    zone_labels, fail_rates, counts_txt = [], [], []
    for lo, hi, lbl in bins:
        m = (s_q >= lo) & (s_q < hi)
        n_tot = int(m.sum())
        n_f = int((m & (y == 0)).sum())
        fr = 100.0 * n_f / max(n_tot, 1)
        zone_labels.append(lbl)
        fail_rates.append(fr)
        counts_txt.append(f"{n_f}/{n_tot} 실패\n({fr:.0f}%)")
    xz = np.arange(4)
    zcols = ["#C0392B", ORANGE, AMBER, TEAL]
    ax1.bar(xz, fail_rates, color=zcols, alpha=0.88, width=0.58)
    for i, (fr, ct) in enumerate(zip(fail_rates, counts_txt)):
        ax1.text(i, fr + 3, ct, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=SLATE)
    ax1.set_xticks(xz)
    ax1.set_xticklabels(zone_labels, fontsize=8.0)
    ax1.set_ylim(0, 124)
    ax1.set_ylabel("실패율 (%)", fontsize=9)
    ax1.set_title("A. Strict5_Q 점수 구간별 실패 위험도 (30점 미만 100% 실패)", fontsize=9.5, fontweight="bold", color=EMERALD)
    ax1.grid(axis="y", alpha=0.25)

    t8 = df[df["is_test8"] == 1].copy().sort_values("Strict5_Q")
    t8_f = t8[t8["label"] == 0]
    t8_s = t8[t8["label"] == 1]
    max_f = float(t8_f["Strict5_Q"].max())
    min_s = float(t8_s["Strict5_Q"].min())
    ax_t8.axvspan(max_f, min_s, color="#E8F6F3", alpha=0.95)
    ax_t8.scatter(t8_f["Strict5_Q"], np.zeros(len(t8_f)), c=ORANGE, marker="^", s=95, zorder=4, label="Test8 실패 (4편)")
    ax_t8.scatter(t8_s["Strict5_Q"], np.zeros(len(t8_s)), c=EMERALD, marker="o", s=95, zorder=4, label="Test8 성공 (4편)")
    offsets = {18: -0.38, 10: 0.36, 48: -0.38, 15: 0.36, 34: 0.36, 47: -0.38, 30: 0.36, 26: -0.38}
    x_nudge = {18: -1.3, 10: 0.6, 47: -0.6, 30: 0.5, 26: 0.8}
    for _, r in t8.iterrows():
        ep_i = int(r["episode"])
        ax_t8.text(r["Strict5_Q"] + x_nudge.get(ep_i, 0.0), offsets.get(ep_i, 0.35), f"EP{ep_i:02d}\n{r['Strict5_Q']:.1f}", ha="center", va="center", fontsize=6.8, fontweight="bold", color=SLATE)
    mid_gap = 0.5 * (max_f + min_s)
    ax_t8.text(mid_gap, 0.0, f"여유 마진\n+{min_s - max_f:.1f}점", ha="center", va="center", fontsize=7.5, fontweight="bold", color=EMERALD)
    ax_t8.set_xlim(22, 90)
    ax_t8.set_ylim(-0.75, 0.78)
    ax_t8.set_yticks([])
    ax_t8.set_xlabel("Strict5_Q 점수 (Explore-31 고정 적합 → Test 8 AUC = 1.000)", fontsize=8.0)
    ax_t8.set_title("B. Held-out Test 8편 완벽 분리 (+14.0점 마진)", fontsize=9.2, fontweight="bold", color=EMERALD)
    ax_t8.grid(axis="x", alpha=0.25)

    cases = [
        (43, "EP43 · 정석 모범 성공 (J0/S0, 83.3점)", EMERALD),
        (34, "EP34 · 완만운반 보상 성공 (J1/S1, 55.5점)", TEAL),
        (2, "EP02 · 아슬아슬 거친 성공 (J3/S1, 30.0점)", BLUE),
        (15, "EP15 · Test8 접근붕괴 실패 (J2/F0, 41.5점)", AMBER),
        (7, "EP07 · 최악 복합 실패 (J2/F0, 6.9점)", ORANGE),
    ]
    xc = np.arange(5)
    bw = 0.15
    for idx, (ep_num, lbl, col) in enumerate(cases):
        r = df[df["episode"] == ep_num].iloc[0]
        vals = [float(r[c]) * 100.0 for c in UCOLS]
        ax2.bar(xc + (idx - 2) * bw, vals, width=bw, color=col, alpha=0.88, label=lbl)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(AXIS_LABELS_1L, fontsize=8.1)
    ax2.set_ylim(0, 128)
    ax2.set_ylabel("5개 물리 축 세부 점수 (0-100)", fontsize=9)
    ax2.set_title("C. 대표 5개 에피소드 5축 세부 진단 프로파일", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.1, frameon=True)

    fig.savefig(FIG_DIR / "fig7_zones_margin_and_cases.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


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
        "kicker": ParagraphStyle("kicker", parent=base["Normal"], fontName=bold, fontSize=8.8, textColor=RL_TEAL, spaceAfter=2),
        "title": ParagraphStyle("title", parent=base["Title"], fontName=bold, fontSize=17.5, leading=22.5, textColor=RL_DARK, alignment=0, spaceAfter=3),
        "sub": ParagraphStyle("sub", parent=base["Normal"], fontName=reg, fontSize=9.2, leading=13.0, textColor=RL_MUTED, spaceAfter=10),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName=bold, fontSize=12.2, leading=15.6, textColor=RL_EMERALD, spaceBefore=6, spaceAfter=3.5),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=bold, fontSize=10.0, leading=13.2, textColor=RL_DARK, spaceBefore=5, spaceAfter=2.5),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName=reg, fontSize=8.8, leading=13.2, textColor=RL_DARK, spaceAfter=3.5),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontName=reg, fontSize=8.6, leading=12.8, textColor=RL_DARK, leftIndent=11, firstLineIndent=-7, spaceAfter=2.6),
        "cap": ParagraphStyle("cap", parent=base["Normal"], fontName=reg, fontSize=7.7, leading=10.5, textColor=RL_MUTED, alignment=1, spaceBefore=2, spaceAfter=5),
        "box": ParagraphStyle("box", parent=base["Normal"], fontName=reg, fontSize=8.6, leading=13.0, textColor=RL_DARK),
        "tbl": ParagraphStyle("tbl", parent=base["Normal"], fontName=reg, fontSize=7.7, leading=10.5, textColor=RL_DARK),
        "tbl_b": ParagraphStyle("tbl_b", parent=base["Normal"], fontName=bold, fontSize=7.7, leading=10.5, textColor=RL_DARK),
        "tbl_h": ParagraphStyle("tbl_h", parent=base["Normal"], fontName=bold, fontSize=7.7, leading=10.5, textColor=colors.white),
    }


def make_table(headers: list[str], rows: list[list[str]], col_widths: list[float], st: dict, highlight_rows: list[int] | None = None) -> Table:
    data = [[Paragraph(h, st["tbl_h"]) for h in headers]]
    hi_set = set(highlight_rows or [])
    for r_idx, row in enumerate(rows):
        sk = "tbl_b" if r_idx in hi_set else "tbl"
        data.append([Paragraph(str(c), st[sk]) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), RL_EMERALD),
        ("GRID", (0, 0), (-1, -1), 0.4, RL_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.6),
    ]
    for r_idx in range(len(rows)):
        bg = RL_MINT if r_idx in hi_set else (RL_SOFT if r_idx % 2 == 1 else colors.white)
        cmds.append(("BACKGROUND", (0, r_idx + 1), (-1, r_idx + 1), bg))
    t.setStyle(TableStyle(cmds))
    return t


def callout_box(html_text: str, st: dict, width: float = 174 * mm, amber: bool = False) -> Table:
    bg = RL_AMBER_BG if amber else RL_MINT
    bd = RL_AMBER_BD if amber else RL_TEAL
    t = Table([[Paragraph(html_text, st["box"])]], colWidths=[width])
    t.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("BOX", (0, 0), (-1, -1), 0.85, bd),
            ("LEFTPADDING", (0, 0), (-1, -1), 8.5),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8.5),
            ("TOPPADDING", (0, 0), (-1, -1), 5.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 5.5),
        ])
    )
    return t


def scaled_image(path: Path, max_w: float = 174 * mm, max_h: float = 70 * mm) -> Image:
    img = Image(str(path))
    iw, ih = float(img.imageWidth), float(img.imageHeight)
    sc = min(max_w / iw, max_h / ih)
    img.drawWidth = iw * sc
    img.drawHeight = ih * sc
    return img


def build_guide_pdf(out_pdf: Path) -> None:
    reg, bold = register_fonts()
    st = make_styles(reg, bold)
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
    )
    story = []

    # ── PAGE 1 ──
    story.append(Paragraph("Alice M1 Real (1차 실로봇 · 왼팔) · 별책 해설서", st["kicker"]))
    story.append(Paragraph("클러스터링 &amp; 품질 점수(Strict5_Q) 친절한 해석 가이드", st["title"]))
    story.append(Paragraph("통합 군집(J0~J3) · 분리 군집(S0~F2) · 품질 점수(Strict5_Q)를 현장에서 쉽게 풀어 읽는 상세 해설", st["sub"]))

    story.append(
        callout_box(
            "<b>한눈에 보는 세 가지 분석의 차이 (시험 비유)</b><br/>"
            "• <b>분류 (Strict5 로지스틱 회귀)</b> = 합격 / 불합격 판정 → “병이 섰는가, 넘어졌는가?” (누수 제외 5-fold 89.6%)<br/>"
            "• <b>2단 클러스터링 (통합 J0~J3 + 분리 S0~F2)</b> = 오답 유형 &amp; 풀이 스타일 분류 → “왜 틀렸고, 어떻게 맞혔는가?”<br/>"
            "• <b>품질 점수 (Strict5_Q, 0~100점)</b> = 세부 채점표 → “성공·실패 안에서도 얼마나 안정적으로 수행했는가?”",
            st,
        )
    )
    story.append(Spacer(1, 5 * mm))
    story.append(Paragraph("1. 우리가 엄선한 5가지 물리 신호(Strict5)를 쉬운 말로 풀면?", st["h1"]))
    story.append(
        Paragraph(
            "389개의 후보 숫자 중에서 우연·중복·비물리 지표를 6단계 게이트로 모두 걸러내고 살아남은 5개 핵심 신호입니다. "
            "어려운 영어 변수명 대신, 실제 로봇 왼팔과 다섯 손가락이 어떻게 움직였는지를 일상어로 번역했습니다.",
            st["body"],
        )
    )
    story.append(
        make_table(
            ["쉬운 이름", "실제 변수명", "로봇 동작에서의 의미", "좋은 방향 (점수 ↑)"],
            [
                ["접근 안정성", "approach_track_err_std", "병에 다가갈 때 목표 궤적에서 손이 흔들리지 않는지", "흔들림이 작을수록 ↑"],
                ["파지 적응도", "novel_finger_sync_at_grasplift_mean", "집고 들 때 네 손가락이 병 형상에 맞춰 깊이 맞물리는지", "적응 편차가 클수록 ↑"],
                ["들기 그립 유지", "novel_lift_closure_slope", "병을 들어 올리는 동안 손아귀 힘이 풀리지 않고 유지되는지", "조임 기울기가 클수록 ↑"],
                ["우측 운반 추진", "carry_right_vy_mean", "박스가 있는 오른쪽(-Y)으로 주춤거림 없이 또렷이 옮기는지", "우측 이동이 뚜렷할수록 ↑"],
                ["개방 후퇴 회전", "novel_post_release_omega_max", "병을 내려놓고 손을 편 직후 깔끔하게 손목을 회전해 빠지는지", "후퇴 회전이 또렷할수록 ↑"],
            ],
            [28 * mm, 52 * mm, 62 * mm, 32 * mm],
            st,
            highlight_rows=[0, 1, 2, 3, 4],
        )
    )
    story.append(Spacer(1, 5 * mm))
    story.append(
        callout_box(
            "<b>왜 통합 군집(J0~J3)과 분리 군집(S0~F2) 두 단계로 나누어 보나요?</b><br/>"
            "• <b>1단계 통합 군집 (전체 48편)</b>: 정답(성공/실패)을 가린 채 로봇의 전체 동작 패턴이 자연스럽게 몇 갈래로 나뉘는지 큰 지도를 그립니다.<br/>"
            "• <b>2단계 분리 군집 (성공 27편 따로 / 실패 21편 따로)</b>: “같은 성공인데 어떤 동작을 교사 데이터로 써야 할까(S0 vs S1)?”와 "
            "“실패한 21편을 고치려면 제어기의 어느 단계부터 손대야 할까(F0 vs F1 vs F2)?”에 대한 <b>정밀 처방전</b>을 뽑아냅니다.",
            st,
        )
    )

    # ── PAGE 2: Joint Clustering ──
    story.append(PageBreak())
    story.append(Paragraph("2. 통합 클러스터링(J0~J3) 해석: 정답 없이 나뉜 4가지 동작 지도", st["h1"]))
    story.append(scaled_image(FIG_DIR / "fig6_hierarchy_and_exceptions.png", max_w=174 * mm, max_h=65 * mm))
    story.append(Paragraph("그림 1. (A) 동작·실패 원인의 4단 계층 구조 (J2·J3 → J1·J0)  (B) 군집 내 예외 4편의 5축 세부 해부", st["cap"]))

    story.append(Paragraph("2.1 통합 군집 4종(J2 · J3 → J1 · J0)의 물리적 의미", st["h2"]))
    story.append(
        Paragraph(
            "• <b>J2 — 접근 불안정 실패형 (10편, 성공 10%, 평균 26.4점)</b>: 병을 잡기도 전인 <b>접근 단계에서 손끝 궤적이 심하게 흔들린(z=+1.54)</b> 그룹입니다. "
            "첫 단추가 잘못 꿰어져 엉뚱한 위치를 잡다 보니 10편 중 9편이 실패했습니다.",
            st["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>J3 — 그립 · 들기 풀림 실패형 (11편, 성공 9%, 평균 31.3점)</b>: 다가갈 때는 차분했지만(z=-0.08), "
            "<b>집는 순간 손가락 맞물림이 약하고(z=-0.93) 들어 올리는 도중 그립이 스르륵 풀려(z=-0.80)</b> 병이 미끄러진 그룹입니다(11편 중 10편 실패).",
            st["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>J1 — 완만 운반 · 파지 보상 성공형 (6편, 성공 100%, 평균 53.6점)</b>: 오른쪽으로 옮기는 속도는 매우 느리지만(carry_vy z=+1.11), "
            "<b>단단한 파지(z=+0.60)와 들기 그립 유지력(z=+0.72)으로 보상해 6편 전원 성공</b>한 ‘제2의 안전 성공 전략’입니다.",
            st["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>J0 — 정석 · 안정 성공형 (21편, 성공 90.5%, 평균 67.8점)</b>: 정석 고안정 성공(S0) 12편 전원이 여기 속하고 심각한 실패(F0·F2)는 0편입니다. "
            "군집과 실제 결과가 어긋난 단 4편의 예외를 <b>그림 1-B</b>로 해부하면 이유가 명확합니다:<br/>"
            "  ① <b>J0 안의 실패 2편</b>: <b>EP13(50.7점)</b>은 들기 유지(31점)·개방(38점) 약점을 점수가 잡아낸 ‘숨은 결함’이고, "
            "<b>EP44(67.7점)</b>는 5축 모두 정상이라 관절 로그에 안 찍히는 <b>외부 미세 접촉·초기 위치 오차</b>가 원인임을 역증명합니다.<br/>"
            "  ② <b>J2·J3 안의 성공 2편</b>: <b>EP24(33.9점)</b>와 <b>EP02(30.0점)</b>는 접근·그립이 무너졌는데도 운 좋게 버틴 ‘요행 성공’입니다.",
            st["bullet"],
        )
    )

    # ── PAGE 3: Split Clustering Deep Dive (NEW DEDICATED PAGE) ──
    story.append(PageBreak())
    story.append(Paragraph("3. 분리 클러스터링(S0/S1 · F0/F1/F2) 심층 해석: 맞춤형 엔지니어링 처방전", st["h1"]))
    story.append(scaled_image(FIG_DIR / "fig8_split_clusters_deep_dive.png", max_w=174 * mm, max_h=60 * mm))
    story.append(Paragraph("그림 2. (A) 분리 군집 5종의 5축 세부 성적표(0~100점 평균)  (B) 통합(J0~J3) × 분리(S0~F0) 정합성 교차표", st["cap"]))

    story.append(Paragraph("3.1 성공 내부 세분화(N=27): 같은 성공도 ‘교과서(S0)’와 ‘보상·요행(S1)’으로 갈린다", st["h2"]))
    story.append(
        Paragraph(
            "• <b>S0 — 정석 고안정 성공 (12편, 평균 74.0점, 범위 62.5~83.3점 · 100% J0 소속)</b>: "
            "접근(74점)·파지(79점)·들기(64점)·<b>우측 운반(81점, -0.076 m/s)</b>·개방 회전(73점)까지 5개 축이 모두 64~81점으로 균형 잡힌 <b>‘골든 트래젝토리’</b>입니다. "
            "로봇 모방학습(Imitation Learning)의 교사 데이터나 기준 궤적으로 반드시 이 12편(EP43·31·26·37·29 등)을 사용해야 합니다.",
            st["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>S1 — 완만 운반 · 보상 성공 (15편, 평균 53.5점, 범위 30.0~65.8점 · S0 대비 -20.5점)</b>: "
            "접근 안정성(77점)은 S0보다도 더 차분하지만, <b>우측 운반 추진력이 39점(-0.038 m/s, S0의 절반 속도)</b>으로 느리고 파지(50점)·들기(46점)도 중간 수준입니다. "
            "이 안에는 ① J0 소속 무난 성공 7편(54~66점), ② 천천히 옮기며 그립으로 버틴 J1 보상 성공 6편(47~63점), "
            "③ <b>학습 데이터에서 반드시 제외해야 할 J2·J3 요행 성공 2편(EP24 33.9점, EP02 30.0점)</b>이 함께 담겨 있습니다.",
            st["bullet"],
        )
    )

    story.append(Paragraph("3.2 실패 내부 세분화(N=21): 3가지 실패 모드별 원인과 로봇 개선 처방전", st["h2"]))
    story.append(
        make_table(
            ["실패 군집", "편수 (평균 Q)", "5축 성적표 핵심 특징 (그림 2-A)", "현장 원인 진단 및 엔지니어링 처방"],
            [
                [
                    "F0\n극단 접근 흔들림",
                    "3편 (27.1점)\nEP07·10·15\n[100% J2]",
                    "• 접근 3.0점 · 파지 5.7점 (완전 붕괴)\n• 운반(47점)·개방(45점)은 오히려 멀쩡",
                    "병에 다가갈 때 이미 궤적이 무너져 헛잡은 채 팔만 이동한 실패.\n→ 처방: 뒷단계 수정 불필요, 접근 구간 PD 게인·감속만 즉시 교정",
                ],
                [
                    "F1\n들기 그립 풀림\n&amp; 미세 경계",
                    "7편 (43.6점)\nEP13·21·28·35\n44·45·48",
                    "• 접근(62점)·파지(54점)·개방(52점) 양호\n• 들기 유지(22.6점)·운반(28점)만 급락",
                    "잡기까지는 성공처럼 잘했으나 들어 올릴 때 손아귀 힘이 풀려 미끄러짐.\n→ 처방: Lift~Carry 구간 손가락 추가 조임(holding torque) 시 최우선 성공 전환 가능!",
                ],
                [
                    "F2\n복합 파지·운반\n·개방 불량",
                    "11편 (25.1점)\nEP01~19에\n10편 집중!",
                    "• 접근(46점) 이후 파지(20점)→들기(27점)\n  →운반(19점)→개방(14점) 도미노 붕괴",
                    "전체 실패의 52%를 차지하는 주력 실패군. 초기 수집 세션(EP01~19)에 집중.\n→ 처방: 단일 파라미터가 아닌 S0 기준 파지~개방 전 구간 모션 재보정",
                ],
            ],
            [27 * mm, 26 * mm, 52 * mm, 69 * mm],
            st,
            highlight_rows=[1],
        )
    )
    story.append(Spacer(1, 2.5 * mm))
    story.append(
        callout_box(
            "<b>통합 × 분리 교차표(그림 2-B)가 증명하는 구조적 일관성</b><br/>"
            "붉은 점선 사분면을 보면 <b>S0(정석 성공) 12편은 단 한 편도 빠짐없이 J0</b>에 들어가고, "
            "<b>F0(극단 접근 실패) 3편은 100% J2</b>에, <b>J1(보상 성공) 6편은 100% S1</b>에 매핑됩니다. "
            "또한 가장 구제 가능성이 높은 <b>F1(평균 43.6점)</b>만 유일하게 J0 경계(EP13·44)까지 걸쳐 있어 우선 개선 타깃을 명확히 알려줍니다.",
            st,
        )
    )

    # ── PAGE 4: Strict5_Q Score & 5 Cases ──
    story.append(PageBreak())
    story.append(Paragraph("4. Strict5_Q 수행 품질 점수 상세 해석 및 5편 진단 스토리", st["h1"]))
    story.append(scaled_image(FIG_DIR / "fig7_zones_margin_and_cases.png", max_w=174 * mm, max_h=68 * mm))
    story.append(Paragraph("그림 3. (A) 점수 4구간별 실패율  (B) Held-out Test 8편 +14.0점 안전 마진  (C) 대표 5사례 5축 세부 진단", st["cap"]))

    story.append(Paragraph("4.1 점수 구간별 해석 가이드 (어느 점수부터 위험한가?)", st["h2"]))
    story.append(
        make_table(
            ["점수 구간", "성공 / 실패", "실패율", "현장에서 읽는 의미"],
            [
                ["0 ~ 30점 (치명적 붕괴)", "0 / 9", "100%", "9편 전원 실패 (F2 주력 + EP07). 전 구간이 무너진 즉시 폐기·교정 구간"],
                ["30 ~ 50점 (결함 경고)", "4 / 10", "71%", "F0·F1·F2 결함 밀집 위험군 (성공 4편 중 2편이 구조적 요행 성공 EP02·EP24)"],
                ["50 ~ 65점 (보상 · 경계)", "12 / 1", "8%", "S1 완만·보상 성공 주력 구간 (유일 실패는 F1 경계선 EP13 50.7점)"],
                ["65 ~ 100점 (안정 · 정석)", "11 / 1", "8%", "S0 정석 성공 밀집 모범 구간 (유일 실패는 외부 미세접촉 EP44 67.7점)"],
            ],
            [37 * mm, 21 * mm, 16 * mm, 100 * mm],
            st,
            highlight_rows=[0, 1],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(Paragraph("4.2 대표 에피소드 5편으로 따라 읽는 진단 스토리 (그림 3-C)", st["h2"]))
    story.append(Paragraph("• <b>EP43 (83.3점 · 정석 모범 성공 J0/S0)</b>: 접근(93)·파지(100)·운반(91) 등 전 구간이 고르게 높은 교과서적 골든 트래젝토리.", st["bullet"]))
    story.append(Paragraph("• <b>EP34 (55.5점 · Test 8 보상 성공 J1/S1)</b>: 우측 운반 속도(0점)는 느렸으나 파지(88점)·개방(70점)·들기(66점)로 완벽히 만회해 성공.", st["bullet"]))
    story.append(Paragraph("• <b>EP02 (30.0점 · 아슬아슬 거친 성공 J3/S1)</b>: 파지(0점)·들기(1점)가 무너졌으나 차분한 접근(68점) 덕에 겨우 성공. 교사 데이터 제외 대상.", st["bullet"]))
    story.append(Paragraph("• <b>EP15 (41.5점 · Test 8 접근 붕괴 실패 J2/F0)</b>: 들기(75점)·개방(82점)은 좋았으나 초반 접근(0점)·파지(2점) 실패로 무너진 F0 전형.", st["bullet"]))
    story.append(Paragraph("• <b>EP07 (6.9점 · 최악 복합 실패 J2/F0)</b>: 접근(0점)·파지(5점)·운반(0점)·개방(0점)이 전 구간에서 무너진 최하위 사례.", st["bullet"]))

    # ── PAGE 5: Q&A ──
    story.append(PageBreak())
    story.append(Paragraph("5. 발표 Q&amp;A: 예상 질문 &amp; 모범 답변 4선", st["h1"]))

    qas = [
        (
            "Q1. 점수가 68점인데 왜 실패(EP44)하고, 30점인데 왜 성공(EP02, EP24)한 경우가 있나요?",
            "→ 관절 각도 CSV만으로 볼 수 있는 영역과 외부 물리 요인을 정직하게 분리해 주기 때문입니다. "
            "EP44(F1)는 로봇 팔·손 움직임 자체는 정석 성공과 같았으나 바닥 마찰·병 초기 위치 편차로 넘어진 사례이고, "
            "EP02·EP24(S1 하위)는 그립과 접근이 크게 흔들렸지만 운 좋게 안 쓰러진 ‘거친 성공’입니다.",
        ),
        (
            "Q2. 통합 군집(J0~J3)만 하면 되지 왜 분리 군집(S0/S1 · F0/F1/F2)을 또 했나요?",
            "→ 실무 활용 목적이 다르기 때문입니다. 통합 군집이 전체 동작 지도를 그린다면, 분리 군집은 성공 중에서 모방학습에 쓸 ‘S0 정석 12편(74점)’과 "
            "제외할 ‘S1 하위 요행 성공’을 가려내고, 실패 21편을 ‘접근만 고치면 되는 F0(3편)’, ‘들기 파지력만 보강하면 바로 살릴 수 있는 F1(7편)’, "
            "‘전반적 재보정이 필요한 초기 세션 F2(11편)’로 나누어 엔지니어에게 구체적 처방전을 줍니다.",
        ),
        (
            "Q3. 채점 기준을 만들 때 테스트 데이터가 섞이는 ‘데이터 누수’는 없었나요?",
            "→ 철저히 차단했습니다. 0~100점 정규화 기준선(5~95백분위)은 오직 탐색용 데이터(Explore 31편)에만 고정했습니다. "
            "그 기준선 그대로 처음 본 Confirm 17편을 채점해 AUC 0.929, Held-out Test 8편에서 AUC 1.000(+14.0점 안전 마진)을 달성했습니다.",
        ),
        (
            "Q4. 이 분석 결과로 Alice M1 실로봇 성공률을 가장 빨리 높이려면 무엇부터 고쳐야 하나요?",
            "→ 1순위는 가장 구제 가능성이 높은 F1(7편, 평균 43.6점)을 살리기 위해 Lift~Carry 구간 손가락 홀딩 토크(추가 조임)를 보강하는 것이고, "
            "2순위는 F0(3편)를 없애기 위한 접근 구간 감속·게인 안정화, 3순위는 EP44 같은 미세 접촉 감지를 위한 촉각·비전 피드백 도입입니다.",
        ),
    ]
    for q, a in qas:
        story.append(callout_box(f"<b>{q}</b><br/>{a}", st))
        story.append(Spacer(1, 3.5 * mm))

    story.append(Spacer(1, 3 * mm))
    story.append(
        callout_box(
            "<b>발표 마무리 한 문장 요약</b><br/>"
            "“분류기는 성패를 89.6%로 예측하고, 통합·분리 2단 클러스터링은 성공을 골든 데이터(S0)와 보상 동작(S1)으로, "
            "실패를 접근 흔들림(F0)·들기 풀림(F1)·복합 불량(F2) 3가지 처방전으로 세분화하며, Strict5_Q 점수는 수행 과정의 질을 "
            "0~100점으로 투명하게 채점합니다.”",
            st,
            amber=True,
        )
    )

    doc.build(story)


def build_guide_md(out_md: Path) -> None:
    md = """# Alice M1 Real (1차 실로봇 · 왼팔) 클러스터링 & 품질 점수(`Strict5_Q`) 친절한 해석 가이드

> 이 문서는 **숫자나 수식에 익숙하지 않은 독자도** “로봇이 왜 실패했는지”, “같은 성공·같은 실패 안에서도 무엇이 어떻게 다른지”, “이 점수를 현장에서 어떻게 읽어야 하는지”를 한눈에 이해할 수 있도록 자세히 풀어 쓴 **별책 해석 가이드**입니다.

---

## 1. 먼저 큰 그림부터: 분류 · 2단 클러스터링 · 점수는 무엇이 다른가요?

| 분석 | 시험 비유 | 답하는 질문 | 이 프로젝트에서의 역할 |
|---|---|---|---|
| **분류 (`Strict5` 로지스틱 회귀)** | 합격 / 불합격 판정 | *"병이 섰는가, 넘어졌는가?"* | 결과(Success / Fail) 예측 (누수 제외 5-fold **89.6%**) |
| **통합 클러스터링 (`J0~J3`)** | 전체 수험생 유형 지도 | *"정답을 가렸을 때 동작이 몇 갈래로 나뉘나?"* | 2가지 성공 전략(`J0, J1`)과 2가지 실패 원인(`J2, J3`) 발견 |
| **분리 클러스터링 (`S0/S1`, `F0~F2`)** | **모범답안 선별 & 오답 처방전** | *"어떤 성공을 본받고, 실패를 어떻게 고칠까?"* | 골든 성공(`S0`) 선별 및 실패 3모드별 맞춤형 제어 처방 도출 |
| **품질 점수 (`Strict5_Q`, 0~100점)** | **세부 채점표** | *"합격/불합격 안에서도 얼마나 깔끔했는가?"* | 정석 모범 성공(83점)과 아슬아슬한 요행 성공(30점) 구분 |

---

## 2. 우리가 엄선한 5가지 물리 신호(`Strict5`), 쉬운 말로 풀면?

389개의 후보 숫자 중에서 우연·중복·비물리 지표를 6단계 게이트로 모두 걸러내고 살아남은 **5개 핵심 신호**입니다.

| 쉬운 이름 | 실제 변수명 | 로봇 동작에서의 의미 | 좋은 방향 (점수 ↑) |
|---|---|---|---|
| **접근 안정성** | `approach_track_err_std` | 병을 잡으러 다가갈 때 목표 궤적에서 손이 흔들리지 않는지 | **흔들림이 작을수록 좋음** |
| **파지 적응도** | `novel_finger_sync_at_grasplift_mean` | 집고 들 때 네 손가락이 병 형상에 맞춰 깊이 맞물리는지 | **적응 편차가 클수록 좋음** |
| **들기 그립 유지** | `novel_lift_closure_slope` | 병을 들어 올리는 동안 손아귀 힘이 풀리지 않고 유지되는지 | **조임 기울기가 클수록 좋음** |
| **우측 운반 추진** | `carry_right_vy_mean` | 박스가 있는 오른쪽(`-Y`)으로 주춤거림 없이 또렷이 옮기는지 | **우측 이동이 뚜렷할수록 좋음** |
| **개방 후퇴 회전** | `novel_post_release_omega_max` | 병을 내려놓고 손을 편 직후 깔끔하게 손목을 회전해 빠지는지 | **후퇴 회전이 또렷할수록 좋음** |

---

## 3. 통합 클러스터링(`J0~J3`) 해석: 정답 없이 나뉜 4가지 동작 지도

![동작·실패 원인의 4단 계층 구조 및 군집 내 예외 4편 해부](figures/fig6_hierarchy_and_exceptions.png)

라벨(성공/실패 정답)을 전혀 알려주지 않고 5개 물리량만으로 48편의 동작을 묶었더니, **2가지 실패 원인과 2가지 성공 전략**이 자동으로 나뉘었습니다.

1. **`J2` — 접근 불안정 실패형 (10편, 성공률 10%, 평균 26.4점)**: 접근 단계에서 손끝 궤적이 심하게 흔들려(`z=+1.54`) 10편 중 9편이 실패한 그룹.
2. **`J3` — 그립 · 들기 풀림 실패형 (11편, 성공률 9.1%, 평균 31.3점)**: 접근은 무난했지만(`z=-0.08`), 파지 맞물림(`z=-0.93`)과 들기 그립 유지(`z=-0.80`)가 무너져 11편 중 10편이 실패한 그룹.
3. **`J1` — 완만 운반 · 파지 보상 성공형 (6편, 성공률 100%, 평균 53.6점)**: 우측 운반 속도는 매우 느리지만(`carry_vy z=+1.11`), 단단한 파지(`z=+0.60`)와 들기 그립 유지력(`z=+0.72`)으로 보상해 6편 전원 성공한 제2의 전략.
4. **`J0` — 정석 · 안정 성공형 (21편, 성공률 90.5%, 평균 67.8점)**: 주력 모범 성공 그룹.
   - **예외 4편 해부 (그림 1-B)**: `J0` 안의 실패 2편 중 **`EP13`(50.7점)**은 들기 유지(`31점`)·개방(`38점`) 약점이 경계선으로 잡힌 숨은 결함이고, **`EP44`(67.7점)**는 5축 모두 정상이라 관절 외적 미세 접촉·초기 위치 오차가 원인임을 보여줍니다. 반대로 `J2·J3` 안의 **`EP24`(33.9점)·`EP02`(30.0점)**는 접근·그립이 무너졌으나 운 좋게 안 쓰러진 요행 성공입니다.

---

## 4. 분리 클러스터링(`S0/S1` · `F0/F1/F2`) 심층 해석: 맞춤형 엔지니어링 처방전

![분리 군집 5종의 5축 세부 성적표 및 통합×분리 교차표](figures/fig8_split_clusters_deep_dive.png)

통합 군집이 전체 지도를 그린다면, 분리 군집은 **성공 27편 내부**와 **실패 21편 내부**를 각각 따로 클러스터링하여 **"어떤 성공 데이터를 학습에 쓸 것인가"**와 **"각 실패를 어떤 제어 파라미터로 고칠 것인가"**를 구체적으로 알려줍니다.

### 4.1 성공 내부 세분화 (`N=27` → `S0` vs `S1`): 같은 성공도 급이 다르다 (+20.5점 격차)

| 성공 군집 | 편수 (통합 분포) | `Strict5_Q` 평균 (범위) | 5축 평균 세부 성적표 (0~100점) | 실무 활용 가이드 |
|---|---:|---:|---|---|
| **`S0` 정석 고안정 성공** | **12편**<br>(`J0` 12편 **100%**) | **74.02점**<br>(62.5 ~ 83.3점) | 접근 **74.1** · 파지 **78.9** · 들기 **63.7** · **우측운반 80.9** · 개방회전 **72.5** | **골든 트래젝토리(Golden Trajectory)**.<br>모방학습 교사 데이터 및 기준 궤적으로 최우선 채택 (`EP43, 31, 26, 37, 29, 39, 30, 47, 42, 27, 36, 16`) |
| **`S1` 완만 운반·보상 성공** | **15편**<br>(`J0` 7 · `J1` 6 · `J2` 1 · `J3` 1) | **53.54점**<br>(30.0 ~ 65.8점) | **접근 76.9** · 파지 50.1 · 들기 46.4 · **우측운반 39.2** · 개방회전 55.1 | 우측 운반 속도(`-0.038 m/s`)가 `S0`(`-0.076 m/s`)의 절반 수준.<br>하위 요행 성공 2편(**`EP24` 33.8점, `EP02` 30.0점**)은 교사 데이터에서 **반드시 제외** 필요 |

- **핵심 통찰**: `S1`은 접근 안정성(`76.9점`)만 보면 오히려 `S0`(`74.1점`)보다 더 조심스럽게 다가갑니다. 그러나 집은 뒤 오른쪽으로 옮기는 추진력이 절반(`39.2점`)으로 떨어지며, 그 안에는 ① `J0` 소속 무난 성공 7편(`54.5~65.7점`), ② 속도를 늦추고 그립으로 버틴 `J1` 보상 성공 6편(`46.9~63.2점`), ③ 그립·접근이 무너진 `J2/J3` 요행 성공 2편(`30.0~33.8점`)의 세 결이 존재합니다.

### 4.2 실패 내부 세분화 (`N=21` → `F0` vs `F1` vs `F2`): 3가지 실패 모드별 처방전

1. **`F0` — 극단적 접근 흔들림 실패 (`3편`: `EP07, EP10, EP15` · 평균 `27.10점` · 100% `J2`)**
   - **5축 성적표 해부**: **접근 안정이 평균 `3.0점`**, 그 직후 **파지 적응도가 `5.7점`**으로 초반에 완전히 붕괴했습니다(`track_err` 원시 평균 `0.0494 rad`, `z=+2.47`). 반면 **우측 운반(`47.4점`)과 개방 후퇴 회전(`44.7점`)은 실패군 중 꽤 멀쩡**합니다.
   - **무슨 일이 벌어졌나?**: 병에 다가가면서 팔이 너무 심하게 흔들려 병을 엉뚱하게 헛잡았고, 이미 잘못 잡힌 상태로 나머지 운반·개방 모션만 정상 수행하다 실패한 유형입니다.
   - **엔지니어링 처방**: 운반이나 놓기 동작을 수정할 필요가 전혀 없습니다. **`approach` 구간의 관절 추종 제어 게인(PD gain) 및 진입 감속 프로파일**만 안정화하면 즉시 사라집니다.

2. **`F1` — 들기 중 그립 풀림 & 미세 경계 실패 (`7편`: `EP44, 13, 35, 48, 28, 45, 21` · 평균 `43.59점`)**
   - **5축 성적표 해부**: 다른 실패군(`F0` 27점, `F2` 25점)보다 점수가 **+17점 이상 높은 ‘아까운 실패’** 그룹입니다. **접근(`61.9점`) · 파지(`53.9점`) · 개방 회전(`51.5점`)은 모두 성공군(`S1`) 수준으로 양호**한데, 유독 **들기 그립 유지(`22.6점`, 원시 기울기 `0.0001 ≈ 0`, `z=-0.83`)와 우측 운반(`28.1점`)만 급락**했습니다.
   - **무슨 일이 벌어졌나?**: 다가가서 병을 쥐는 것까지는 성공처럼 잘 해냈으나, **병을 공중으로 들어 올리고 옆으로 옮기는 동안 손가락 조임 힘이 유지되지 않아 미세하게 미끄러지거나 막판 접촉(`EP44`, `EP13`)으로 넘어진 사례**입니다.
   - **엔지니어링 처방 (최우선 타깃!)**: 이미 기본 자세가 완성되어 있으므로, **`lift ~ carry_right` 구간에서 손가락 닫힘 명령을 미세하게 추가 증분(holding torque 보강)**하기만 해도 가장 적은 노력으로 성공률을 즉시 끌어올릴 수 있는 **1순위 구제 가능 그룹**입니다.

3. **`F2` — 복합 파지·운반·개방 연쇄 불량 (`11편`: `EP01, 03, 04, 05, 06, 08, 11, 12, 18, 19, 25` · 평균 `25.09점`)**
   - **5축 성적표 해부**: 전체 실패 21편 중 절반 이상(**52.4%**)을 차지하는 주력 실패군이자 평균 점수가 가장 낮은 그룹입니다. 접근(`46.3점`)부터 다소 불안정한 뒤 **파지(`19.7점`) → 들기(`26.9점`) → 운반(`18.8점`) → 개방 회전(`13.8점`)까지 집기 이후 전 과정이 도미노처럼 무너졌습니다.**
   - **숨은 세션 패턴 발견**: 소속 에피소드 11편 중 무려 **10편이 `EP01 ~ EP19` 초반 번호에 집중**되어 있습니다! (반면 정석 성공 `S0` 12편은 `EP16` 1편을 제외한 11편이 `EP26 ~ EP47` 후반 번호에 집중)
   - **엔지니어링 처방**: 특정 한 단계의 작은 실수가 아니라 초기 수집 세션의 전반적 파지 자세·운반 궤적·개방 동작 미숙이 겹친 총체적 불량군이므로, 후반에 정립된 **`S0` 골든 트래젝토리 기준으로 파지~개방 전체 모션 플래닝을 재보정**해야 합니다.

### 4.3 통합(`J0~J3`) × 분리(`S0~F0`) 교차표가 증명하는 정합성 (그림 2-B)
- **`S0`(정석 성공) 12편 → 100% `J0`** / **`J1`(보상 성공) 6편 → 100% `S1`** / **`F0`(극단 접근 실패) 3편 → 100% `J2`**.
- 가장 점수가 높은 실패군인 **`F1`(평균 43.6점)**만이 `J3`(4편)에서 `J0` 경계(`EP13, EP44` 2편)까지 걸쳐 있어, 성공에 가장 근접한 경계 실패임을 교차표에서도 일관되게 확인시켜 줍니다.

---

## 5. `Strict5_Q` 수행 품질 점수 상세 해석 및 5편 진단 스토리

![점수 4구간별 실패율, Test 8 안전 마진 및 대표 5사례 5축 진단](figures/fig7_zones_margin_and_cases.png)

### 5.1 점수 구간별 해석 가이드 (`Explore-31` 고정 적합 기준)

| 점수 구간 | 성공 / 실패 | 실패율 | 현장에서 읽는 의미 |
|---|---:|---:|---|
| **0 ~ 30점 (치명적 붕괴)** | 0 / 9 | **100%** | 9편 전원 실패 (`F2` 주력 + `EP07`). 전 구간이 무너진 즉시 폐기·교정 구간 |
| **30 ~ 50점 (결함 경고)** | 4 / 10 | **71%** | `F0·F1·F2` 결함 밀집 위험군 (성공 4편 중 2편이 구조적 요행 성공 `EP02`·`EP24`) |
| **50 ~ 65점 (보상 · 경계)** | 12 / 1 | **8%** | `S1` 완만·보상 성공 주력 구간 (유일 실패는 `F1` 경계선 `EP13` 50.7점) |
| **65 ~ 100점 (안정 · 정석)** | 11 / 1 | **8%** | `S0` 정석 성공 밀집 모범 구간 (유일 실패는 외부 미세접촉 `EP44` 67.7점) |

- **무누수 검증 완벽 통과**: `Explore` 31편에만 기준선을 고정한 채 처음 본 **Confirm 17편에서 AUC 0.929**, **Held-out Test 8편에서 AUC 1.000 (`+14.0점` 안전 마진)**을 달성했습니다.

### 5.2 대표 에피소드 5편 진단 스토리 (그림 3-C)
1. **`EP43` (83.3점 · 정석 모범 성공 `J0/S0`)**: 접근(`93`)·파지(`100`)·운반(`91`) 등 전 구간이 높은 교과서적 골든 트래젝토리.
2. **`EP34` (55.5점 · Test 8 보상 성공 `J1/S1`)**: 우측 운반 속도(`0점`)는 느렸으나 파지(`88점`)·개방(`70점`)·들기(`66점`)로 완벽히 보상해 성공.
3. **`EP02` (30.0점 · 아슬아슬 거친 성공 `J3/S1`)**: 파지(`0점`)·들기(`1점`)가 무너졌으나 차분한 접근(`68점`) 덕에 겨우 성공. 교사 데이터 제외 대상.
4. **`EP15` (41.5점 · Test 8 접근 붕괴 실패 `J2/F0`)**: 들기(`75점`)·개방(`82점`)은 좋았으나 초반 접근(`0점`)·파지(`2점`) 실패로 무너진 `F0` 전형.
5. **`EP07` (6.9점 · 최악 복합 실패 `J2/F0`)**: 접근(`0점`)·파지(`5점`)·운반(`0점`)·개방(`0점`)이 전 구간에서 무너진 최하위 사례.

---

## 6. 발표 Q&A: 예상 질문 & 모범 답변 4선

- **Q1. 점수가 68점인데 왜 실패(`EP44`)하고, 30점인데 왜 성공(`EP02`, `EP24`)한 경우가 있나요?**  
  → *"관절 각도 CSV만으로 볼 수 있는 영역과 외부 물리 요인을 정직하게 분리해 주기 때문입니다. `EP44`(`F1`)는 로봇 팔·손 움직임 자체는 정석 성공과 같았으나 바닥 마찰·병 초기 위치 편차로 넘어진 사례이고, `EP02`·`EP24`(`S1` 하위)는 그립과 접근이 크게 흔들렸지만 운 좋게 안 쓰러진 '거친 성공'입니다."*
- **Q2. 통합 군집(`J0~J3`)만 하면 되지 왜 분리 군집(`S0/S1` · `F0/F1/F2`)을 또 했나요?**  
  → *"실무 활용 목적이 다르기 때문입니다. 통합 군집이 전체 동작 지도를 그린다면, 분리 군집은 성공 중에서 모방학습에 쓸 **'S0 정석 12편(74점)'**과 제외할 **'S1 하위 요행 성공'**을 가려내고, 실패 21편을 **'접근만 고치면 되는 F0(3편)'**, **'들기 파지력만 보강하면 바로 살릴 수 있는 F1(7편)'**, **'전반적 재보정이 필요한 초기 세션 F2(11편)'**로 나누어 엔지니어에게 구체적 처방전을 줍니다."*
- **Q3. 채점 기준을 만들 때 테스트 데이터가 섞이는 '데이터 누수'는 없었나요?**  
  → *"철저히 차단했습니다. 0~100점 정규화 기준선(5~95백분위)은 오직 탐색용 데이터(`Explore` 31편)에만 고정했습니다. 그 기준선 그대로 처음 본 `Confirm` 17편을 채점해 **AUC 0.929**, Held-out `Test 8`편에서 **AUC 1.000 (+14.0점 안전 마진)**을 달성했습니다."*
- **Q4. 이 분석 결과로 Alice M1 실로봇 성공률을 가장 빨리 높이려면 무엇부터 고쳐야 하나요?**  
  → *"1순위는 가장 구제 가능성이 높은 **`F1`(7편, 평균 43.6점)**을 살리기 위해 Lift~Carry 구간 손가락 홀딩 토크(추가 조임)를 보강하는 것이고, 2순위는 **`F0`(3편)**를 없애기 위한 접근 구간 감속·게인 안정화, 3순위는 `EP44` 같은 미세 접촉 감지를 위한 촉각·비전 피드백 도입입니다."*

> **발표 마무리 한 문장 요약**  
> *"분류기는 성패를 89.6%로 예측하고, 통합·분리 2단 클러스터링은 성공을 골든 데이터(`S0`)와 보상 동작(`S1`)으로, 실패를 접근 흔들림(`F0`)·들기 풀림(`F1`)·복합 불량(`F2`) 3가지 처방전으로 세분화하며, `Strict5_Q` 점수는 수행 과정의 질을 0~100점으로 투명하게 채점합니다."*
"""
    out_md.write_text(md, encoding="utf-8")


def main() -> None:
    df = pd.read_csv(DATA_DIR / "episode_strict5_clustering_results.csv").sort_values("episode").reset_index(drop=True)
    build_guide_figures(df)
    build_guide_md(PKG / "Alice_M1_Real_Strict5_Interpretation_Guide.md")
    build_guide_pdf(PKG / "Alice_M1_Real_Strict5_Interpretation_Guide.pdf")
    print("Generated 5-page Interpretation Guide MD, PDF, and Figures 6, 7 & 8.")


if __name__ == "__main__":
    main()
