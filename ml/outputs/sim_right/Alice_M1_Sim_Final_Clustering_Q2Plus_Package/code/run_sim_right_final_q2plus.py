#!/usr/bin/env python3
"""Build Final Sim Right Package: Original Interpretable Clustering (J0/J1/J2 + S0/S1/F1/F0) + Upgraded Q2_Plus Quality Metric.

Generates:
  - Comparison figures (fig3_q2_plus_comparison.png, fig4_q2_plus_cluster_alignment_ranking.png)
  - Copies original clustering figures (fig1_joint_clustering.png, fig2_split_clustering.png)
  - Complete 5-page Korean PDF & Markdown report covering:
      1. Pipeline design philosophy & Dev-35 leakage-free setup
      2. Feature selection rationale (Original 6 + Upgraded 2 = 8 physics features)
      3. Two-stage Clustering (Joint J0/J1/J2 + Split F0/F1 & S0/S1) & Crosstab explanation
      4. Upgraded Quality Metric (Q2_Plus) formula, Dev-35->Test-8 & Scene A/B & 129-aug validation
      5. Episode case studies & Demo Day inference guide
  - Deployable artifacts (final_clustering_q2plus.joblib, q2_plus_config.json)
  - Compressed ZIP archive ready for submission/sharing
"""

from __future__ import annotations

import json
import re
import shutil
import sys
import warnings
import zipfile
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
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
from scipy.stats import kruskal, mannwhitneyu
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from evaluate_sim_right_improvements import AUG_ROOT, extract_all_features_for_csv  # noqa: E402

FEAT43_CSV = ROOT / "ml" / "outputs" / "sim_right" / "improvements" / "all_43_features_merged.csv"
ORIG_CLUST_DIR = ROOT / "ml" / "outputs" / "sim_right" / "clustering"
TEAM_DIR = Path(r"c:\Users\semin\Documents\카카오톡 받은 파일\Alice_M1_Sim_공유\data")

PKG_DIR = ROOT / "ml" / "outputs" / "sim_right" / "Alice_M1_Sim_Final_Clustering_Q2Plus_Package"
ZIP_PATH = ROOT / "ml" / "outputs" / "sim_right" / "Alice_M1_Sim_Final_Clustering_Q2Plus_Package.zip"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

EMERALD = "#0E6251"
TEAL = "#148F77"
ORANGE = "#D35400"
AMBER = "#F39C12"
SLATE = "#2C3E50"
BLUE = "#2980B9"

RL_EMERALD = colors.HexColor("#0E6251")
RL_TEAL = colors.HexColor("#148F77")
RL_MINT = colors.HexColor("#E8F6F3")
RL_SOFT = colors.HexColor("#F7FAF9")
RL_LINE = colors.HexColor("#CFD8DC")
RL_MUTED = colors.HexColor("#546E7A")
RL_DARK = colors.HexColor("#1B2631")

ORIG_CLUSTER_COLS = [
    "rep_hold_cancel",
    "rep_rel_tilt_deg",
    "palm_motion_onset_relative_to_opening_complete_s",
    "log_release_trans_energy",
    "rep_hold_elbow_wrist",
    "grasp_max_hand_closure",
]

Q2_PLUS_SPEC = [
    ("palm_motion_onset_detected", "invert"),
    ("palm_motion_onset_relative_to_opening_complete_s", "as_is"),
    ("rep_hold_cancel", "as_is"),
    ("log_release_trans_energy", "invert"),
    ("grasp_max_hand_closure", "invert"),
    ("rep_hold_elbow_wrist", "as_is"),
    ("approach_speed_maxabs", "invert"),
    ("novel_omega_place_maxabs", "invert"),
]


def cohen_d(x1: np.ndarray, x0: np.ndarray) -> float:
    n1, n0 = len(x1), len(x0)
    sp = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / (n1 + n0 - 2))
    return float((np.mean(x1) - np.mean(x0)) / sp) if sp > 1e-12 else 0.0


def fit_q_params(ref_df: pd.DataFrame) -> dict:
    params = {}
    for col, direction in Q2_PLUS_SPEC:
        arr = ref_df[col].to_numpy(float)
        q05, q50, q95 = np.percentile(arr, [5, 50, 95])
        params[col] = {
            "direction": direction,
            "q05": float(q05),
            "q50": float(q50),
            "q95": float(q95),
        }
    return params


def compute_scores(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    u = {}
    for col, p in params.items():
        arr = df[col].to_numpy(float)
        if col == "palm_motion_onset_detected":
            u[col] = 1.0 - np.clip(arr, 0.0, 1.0)
        else:
            raw = np.clip((arr - p["q05"]) / max(p["q95"] - p["q05"], 1e-6), 0.0, 1.0)
            u[col] = raw if p["direction"] == "as_is" else (1.0 - raw)

    u_onset = 0.50 * u["palm_motion_onset_detected"] + 0.50 * u["palm_motion_onset_relative_to_opening_complete_s"]
    u_k = u["rep_hold_cancel"]
    u_e = u["log_release_trans_energy"]
    u_om = u["novel_omega_place_maxabs"]
    u_rel_plus = 0.65 * u_e + 0.35 * u_om
    u_gc = 0.55 * u["grasp_max_hand_closure"] + 0.45 * u["rep_hold_elbow_wrist"]
    u_app = u["approach_speed_maxabs"]

    orig_q1 = 100.0 * (0.35 * u_onset + 0.30 * u_k + 0.20 * u_e + 0.15 * u_gc)
    orig_q2 = 100.0 * (0.45 * u_k + 0.30 * u_e + 0.25 * u_gc) * (0.45 + 0.55 * u_onset)
    q2_app = 100.0 * (0.20 * u_app + 0.35 * u_k + 0.25 * u_e + 0.20 * u_gc) * (0.45 + 0.55 * u_onset)
    q2_plus = 100.0 * (0.20 * u_app + 0.35 * u_k + 0.25 * u_rel_plus + 0.20 * u_gc) * (0.45 + 0.55 * u_onset)

    return pd.DataFrame({
        "Orig_Q1_Linear": orig_q1,
        "Orig_Q2_Mult": orig_q2,
        "Q2_App20_7feat": q2_app,
        "Q2_Plus_8feat": q2_plus,
        "sub_approach": 100.0 * u_app,
        "sub_cancel_K": 100.0 * u_k,
        "sub_release_E_omega": 100.0 * u_rel_plus,
        "sub_grip_coord": 100.0 * u_gc,
        "sub_onset_gate": 100.0 * u_onset,
    })


def diagnose_top2(row: pd.Series) -> str:
    items = [
        ("접근과속", float(row["sub_approach"])),
        ("운반상쇄저하", float(row["sub_cancel_K"])),
        ("개방충격/회전", float(row["sub_release_E_omega"])),
        ("파지·협응저하", float(row["sub_grip_coord"])),
        ("조기이동개방", float(row["sub_onset_gate"])),
    ]
    items.sort(key=lambda x: x[1])
    return f"{items[0][0]}({items[0][1]:.0f}), {items[1][0]}({items[1][1]:.0f})"


def make_figures(df: pd.DataFrame, scores43: pd.DataFrame, comp: pd.DataFrame, fig_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    y = df["label"].to_numpy(int)

    # ── Fig 3: Quality Metric Comparison (Team vs Orig Q1/Q2 vs Q2_App vs Q2_Plus) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2))
    order = ["Team_Process", "Team_Euclid", "Orig_Q1_Linear", "Orig_Q2_Mult", "Q2_App20_7feat", "Q2_Plus_8feat"]
    labels = ["팀원\nProcess", "팀원\nEuclid", "기존 Q1\n선형(6)", "기존 Q2\n승법(6)", "중간안\n+접근(7)", "최종 개량\nQ2_Plus(8)"]
    sub = comp.set_index("metric").loc[order].reset_index()
    x = np.arange(len(sub))
    w = 0.20

    ax1.bar(x - 1.5 * w, sub["auc_all"], width=w, color=EMERALD, label="전체 AUC (43)")
    ax1.bar(x - 0.5 * w, sub["auc_scene_A"], width=w, color=BLUE, label="장면 A AUC")
    ax1.bar(x + 0.5 * w, sub["auc_scene_B"], width=w, color=ORANGE, alpha=0.88, label="장면 B AUC")
    ax1.bar(x + 1.5 * w, sub["auc_dev35"], width=w, color=TEAL, alpha=0.75, label="Dev 35 AUC")
    for i, r in sub.iterrows():
        ax1.text(i - 1.5 * w, r["auc_all"] + 0.012, f"{r['auc_all']:.3f}", ha="center", fontsize=6.6, fontweight="bold", color=EMERALD)
        ax1.text(i - 0.5 * w, r["auc_scene_A"] + 0.012, f"{r['auc_scene_A']:.2f}", ha="center", fontsize=6.5, color=BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.0)
    ax1.set_ylim(0.50, 1.04)
    ax1.set_ylabel("ROC AUC", fontsize=9)
    ax1.set_title("A. 품질 메트릭 단계별 개량 효과 (Dev-35 고정 기준)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.3, ncol=2)

    # Panel B: Cohen's d & Aug MAD
    ax2.bar(x - 0.16, sub["cohen_d"], width=0.32, color=TEAL, label="성공−실패 효과크기 Cohen's d (↑)")
    ax2_t = ax2.twinx()
    valid_m = sub["aug_within_mad"].notna().to_numpy()
    ax2_t.plot(x[valid_m] + 0.16, sub.loc[valid_m, "aug_within_mad"], marker="D", color=ORANGE, lw=2.0, ms=6, label="129편 증강 평균편차 MAD (↓)")
    for i, r in sub.iterrows():
        ax2.text(i - 0.16, r["cohen_d"] + 0.04, f"{r['cohen_d']:.2f}", ha="center", fontsize=7.4, fontweight="bold", color=EMERALD)
        if pd.notna(r["aug_within_mad"]):
            ax2_t.text(i + 0.16, r["aug_within_mad"] + 0.03, f"{r['aug_within_mad']:.3f}", ha="center", fontsize=7.2, color=ORANGE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylim(0, 2.25)
    ax2_t.set_ylim(0, 0.90)
    ax2.set_ylabel("Cohen's d (성공 vs 실패)", fontsize=9, color=EMERALD)
    ax2_t.set_ylabel("증강 사본 간 평균편차 MAD (점)", fontsize=9, color=ORANGE)
    ax2.set_title("B. 분리 효과크기(Cohen's d) vs 증강 강건성(MAD)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax2.grid(axis="y", alpha=0.25)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_t.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.3)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_q2_plus_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 4: Q2_Plus Alignment with Original Clusters (J0/J1/J2 & S0/S1/F1/F0) + 43 Ranking ──
    s_plus = scores43["Q2_Plus_8feat"].to_numpy(float)
    fig = plt.figure(figsize=(12.6, 7.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.95], hspace=0.36, wspace=0.22)
    ax1, ax2 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    j_order = ["J0", "J1", "J2"]
    j_names = ["J0\n정상·안정\n(n=27, 56%)", "J1\n운반불안정·과닫힘\n(n=10, 20%)", "J2\n조기이동·고충격\n(n=6, 0%)"]
    j_data = [s_plus[df["joint_cluster"] == k] for k in j_order]
    bp1 = ax1.boxplot(j_data, positions=[0, 1, 2], widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp1["boxes"], [TEAL, AMBER, ORANGE]):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    for idx, k in enumerate(j_order):
        m = df["joint_cluster"] == k
        for lv, col, mk in [(1, EMERALD, "o"), (0, ORANGE, "^")]:
            mm = m & (df["label"] == lv)
            if mm.any():
                jit = np.linspace(-0.12, 0.12, mm.sum())
                ax1.scatter(idx + jit, s_plus[mm], c=col, marker=mk, s=38, alpha=0.88, zorder=4)
        ax1.text(idx, 97, f"평균 {s_plus[m].mean():.1f}", ha="center", fontsize=8.2, fontweight="bold", color=SLATE)
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(j_names, fontsize=8.2)
    ax1.set_ylim(0, 106)
    ax1.set_ylabel("Q2_Plus 점수 (0-100)", fontsize=9)
    ax1.set_title("A. 원래 통합 군집별 Q2_Plus 정렬 (J0 > J1 > J2)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax1.grid(axis="y", alpha=0.25)

    s_order = ["S0", "S1", "F1", "F0"]
    s_names = ["S0\n정석 성공\n(n=10)", "S1\n보정 성공\n(n=7)", "F1\n미세·경계 실패\n(n=16)", "F0\n명확 결함 실패\n(n=10)"]
    s_data = [s_plus[df["split_cluster"] == k] for k in s_order]
    bp2 = ax2.boxplot(s_data, positions=[0, 1, 2, 3], widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp2["boxes"], [EMERALD, TEAL, AMBER, ORANGE]):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    for idx, k in enumerate(s_order):
        m = df["split_cluster"] == k
        col = EMERALD if k.startswith("S") else ORANGE
        mk = "o" if k.startswith("S") else "^"
        jit = np.linspace(-0.12, 0.12, m.sum())
        ax2.scatter(idx + jit, s_plus[m], c=col, marker=mk, s=38, alpha=0.88, zorder=4)
        ax2.text(idx, 97, f"평균 {s_plus[m].mean():.1f}", ha="center", fontsize=8.2, fontweight="bold", color=SLATE)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(s_names, fontsize=8.2)
    ax2.set_ylim(0, 106)
    ax2.set_ylabel("Q2_Plus 점수 (0-100)", fontsize=9)
    ax2.set_title("B. 원래 분리 군집별 Q2_Plus 정렬 (S0 > S1 > F1 > F0)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax2.grid(axis="y", alpha=0.25)

    pdf = df[["episode", "label", "split"]].copy()
    pdf["score"] = s_plus
    pdf = pdf.sort_values("score", ascending=False).reset_index(drop=True)
    xr = np.arange(len(pdf))
    cols_bar = [TEAL if l == 1 else ORANGE for l in pdf["label"]]
    hatches = ["//" if sp == "test8" else "" for sp in pdf["split"]]
    bars = ax3.bar(xr, pdf["score"], color=cols_bar, alpha=0.86, width=0.74, edgecolor="#1B2631", linewidth=0.4)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
    ax3.axhline(pdf[pdf["label"] == 1]["score"].mean(), color=EMERALD, ls="--", lw=1.2, label=f"성공 평균 ({pdf[pdf['label']==1]['score'].mean():.1f}점)")
    ax3.axhline(pdf[pdf["label"] == 0]["score"].mean(), color="#C0392B", ls=":", lw=1.2, label=f"실패 평균 ({pdf[pdf['label']==0]['score'].mean():.1f}점)")
    ax3.set_xticks(xr)
    ax3.set_xticklabels([f"{int(e):02d}" for e in pdf["episode"]], fontsize=7.0)
    ax3.set_ylim(0, 106)
    ax3.set_xlabel("원본 에피소드 번호 (청록=성공, 주황=실패, 빗금=Held-out Test 8 · Test 8 AUC = 1.000)", fontsize=8.5)
    ax3.set_ylabel("Q2_Plus 점수 (0-100)", fontsize=9)
    ax3.set_title("C. 원본 43편 전체 Q2_Plus 수행 품질 순위 (전체 AUC 0.898 · Cohen's d 1.77)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax3.grid(axis="y", alpha=0.25)
    ax3.legend(loc="upper right", fontsize=8.0)

    fig.savefig(fig_dir / "fig4_q2_plus_cluster_alignment_ranking.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 5: 3-Tier Failure Hierarchy & J0 Internal Failure Breakdown ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.7), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: 3-tier stacked bar (Success vs Fail + Mean Q2_Plus + Mechanism labels)
    tiers = ["J2\n조기이동·고충격\n(실패원인 1순위)", "J1\n운반불안정·과닫힘\n(실패원인 2순위)", "J0\n정상·안정 동작\n(정석+미세경계)"]
    j_keys = ["J2", "J1", "J0"]
    succ_cnts = [int(((df["joint_cluster"] == k) & (df["label"] == 1)).sum()) for k in j_keys]
    fail_cnts = [int(((df["joint_cluster"] == k) & (df["label"] == 0)).sum()) for k in j_keys]
    mean_qs = [float(s_plus[df["joint_cluster"] == k].mean()) for k in j_keys]
    ypos = np.arange(3)
    ax1.barh(ypos, fail_cnts, color=ORANGE, alpha=0.85, height=0.52, label="실패 (Fail)")
    ax1.barh(ypos, succ_cnts, left=fail_cnts, color=TEAL, alpha=0.88, height=0.52, label="성공 (Success)")
    for i, (fc, sc_n, mq) in enumerate(zip(fail_cnts, succ_cnts, mean_qs)):
        tot = fc + sc_n
        sr = 100.0 * sc_n / tot
        ax1.text(tot + 0.6, i, f"n={tot} (성공 {sr:.0f}%)\n평균 {mq:.1f}점", va="center", fontsize=8.0, fontweight="bold", color=SLATE)
    ax1.set_yticks(ypos)
    ax1.set_yticklabels(tiers, fontsize=8.3)
    ax1.set_xlim(0, 36.5)
    ax1.set_xlabel("에피소드 수 (편)", fontsize=9)
    ax1.set_title("A. 실패 원인의 3단 계층 구조 (J2 → J1 → J0)", fontsize=10.0, fontweight="bold", color=EMERALD)
    ax1.grid(axis="x", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: J0 internal 12 failed episodes heatmap (Hidden defect 6 vs Subtle contact 6)
    j0_fail = df[(df["joint_cluster"] == "J0") & (df["label"] == 0)].copy()
    j0_fail["q2_plus"] = s_plus[(df["joint_cluster"] == "J0") & (df["label"] == 0)]
    for col in ("sub_approach", "sub_cancel_K", "sub_release_E_omega", "sub_grip_coord", "sub_onset_gate"):
        j0_fail[col] = scores43.loc[j0_fail.index, col].to_numpy(float)
    j0_fail = j0_fail.sort_values("q2_plus", ascending=True).reset_index(drop=True)

    sub_cols = ["sub_approach", "sub_cancel_K", "sub_release_E_omega", "sub_grip_coord", "sub_onset_gate"]
    mat = j0_fail[sub_cols].to_numpy(float)
    im = ax2.imshow(mat, cmap="RdYlGn", vmin=0, vmax=100, aspect="auto")
    ax2.set_xticks(range(5))
    ax2.set_xticklabels(["접근\n안정", "운반\n상쇄 K", "개방\n충격/회전", "파지·\n협응", "조기이동\n게이트"], fontsize=8.0)
    ylabels_j0 = [
        f"EP{int(r['episode']):02d} ({r['q2_plus']:.1f}점) {'[숨은결함]' if r['q2_plus'] < 55 else '[미세경계]'}"
        for _, r in j0_fail.iterrows()
    ]
    ax2.set_yticks(range(len(j0_fail)))
    ax2.set_yticklabels(ylabels_j0, fontsize=7.6)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            val = mat[i, j]
            txt_c = "white" if val < 28 else "#1B2631"
            ax2.text(j, i, f"{val:.0f}", ha="center", va="center", fontsize=7.5, fontweight="bold", color=txt_c)
    ax2.axhline(5.5, color="#1B2631", ls="--", lw=1.6)
    ax2.set_title("B. J0 내부 실패 12편 해부: 숨은 단일결함(상단 6) vs 미세접촉 실패(하단 6)", fontsize=9.5, fontweight="bold", color=EMERALD)
    fig.colorbar(im, ax=ax2, fraction=0.038, pad=0.02, label="세부 점수 (0-100)")
    plt.tight_layout()
    fig.savefig(fig_dir / "fig5_failure_hierarchy_and_j0_breakdown.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 6: Q2_Plus 4-Zone Failure Risk, Test-8 Margin & Representative Case Breakdown ──
    fig = plt.figure(figsize=(13.0, 5.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.08, 1.25], height_ratios=[1.35, 0.75], hspace=0.42, wspace=0.24)
    ax1 = fig.add_subplot(gs[0, 0])
    ax_t8 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[:, 1])

    # Panel A (Top-Left): 4-Zone Failure Rate
    bins = [(0, 40, "0~40점\n치명적 붕괴"), (40, 65, "40~65점\n결함 경고"), (65, 80, "65~80점\n경계·보정"), (80, 101, "80~100점\n안정·정석")]
    zone_labels, fail_rates, counts_txt = [], [], []
    for lo, hi, lbl in bins:
        m = (s_plus >= lo) & (s_plus < hi)
        n_tot = int(m.sum())
        n_f = int((m & (y == 0)).sum())
        zone_labels.append(lbl)
        fail_rates.append(100.0 * n_f / max(n_tot, 1))
        counts_txt.append(f"{n_f}/{n_tot} 실패\n({100.0 * n_f / max(n_tot, 1):.0f}%)")
    xz = np.arange(4)
    zcols = ["#C0392B", ORANGE, AMBER, TEAL]
    ax1.bar(xz, fail_rates, color=zcols, alpha=0.88, width=0.58)
    for i, (fr, ct) in enumerate(zip(fail_rates, counts_txt)):
        ax1.text(i, fr + 3, ct, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=SLATE)
    ax1.set_xticks(xz)
    ax1.set_xticklabels(zone_labels, fontsize=8.0)
    ax1.set_ylim(0, 122)
    ax1.set_ylabel("실패율 (%)", fontsize=9)
    ax1.set_title("A. Q2_Plus 점수 구간별 실패 위험도 (40점 미만 100% 실패)", fontsize=9.6, fontweight="bold", color=EMERALD)
    ax1.grid(axis="y", alpha=0.25)

    # Panel A-2 (Bottom-Left): Held-out Test 8 Margin Strip
    t8 = df[df["split"] == "test8"].copy()
    t8["q2_plus"] = s_plus[df["split"] == "test8"]
    t8_f = t8[t8["label"] == 0].sort_values("q2_plus")
    t8_s = t8[t8["label"] == 1].sort_values("q2_plus")
    ax_t8.axvspan(float(t8_f["q2_plus"].max()), float(t8_s["q2_plus"].min()), color="#E8F6F3", alpha=0.95)
    ax_t8.scatter(t8_f["q2_plus"], np.zeros(len(t8_f)), c=ORANGE, marker="^", s=95, zorder=4, label="Test8 실패 (4편)")
    ax_t8.scatter(t8_s["q2_plus"], np.zeros(len(t8_s)), c=EMERALD, marker="o", s=95, zorder=4, label="Test8 성공 (4편)")
    for _, r in t8.iterrows():
        ep_i = int(r["episode"])
        if ep_i == 30:
            off = -0.36
        elif r["label"] == 1:
            off = 0.34
        else:
            off = -0.36
        ax_t8.text(r["q2_plus"], off, f"EP{ep_i:02d}\n{r['q2_plus']:.1f}", ha="center", va="center", fontsize=6.8, fontweight="bold", color=SLATE)
    mid_gap = 0.5 * (float(t8_f["q2_plus"].max()) + float(t8_s["q2_plus"].min()))
    ax_t8.text(mid_gap - 1.2, 0.44, f"여유 마진\n+{float(t8_s['q2_plus'].min()) - float(t8_f['q2_plus'].max()):.1f}점", ha="center", va="center", fontsize=7.5, fontweight="bold", color=EMERALD)
    ax_t8.set_xlim(22, 102)
    ax_t8.set_ylim(-0.72, 0.78)
    ax_t8.set_yticks([])
    ax_t8.set_xlabel("Q2_Plus 점수 (Dev-35 고정 기준 → Held-out Test 8 AUC = 1.000)", fontsize=8.0)
    ax_t8.set_title("B. Held-out Test 8편 완벽 분리 (+11.6점 마진)", fontsize=9.2, fontweight="bold", color=EMERALD)
    ax_t8.grid(axis="x", alpha=0.25)

    # Panel C (Right): 5-Axis Diagnostic Profile of 5 Archetype Episodes
    cases = [
        (21, "EP21 · 정석 성공 (S0, 93.6점)", EMERALD),
        (52, "EP52 · 보정 성공 (S1, 82.6→73.8 교정)", TEAL),
        (48, "EP48 · 아슬아슬 성공 (J1/S1, 54.2점)", BLUE),
        (38, "EP38 · 숨은 결함 실패 (Test8, 41.1→33.9)", AMBER),
        (51, "EP51 · 최악 복합 실패 (J2/F0, 6.6점)", ORANGE),
    ]
    axis_names = ["접근 안정", "운반 상쇄 K", "개방 충격/회전", "파지·협응", "조기이동 게이트"]
    xc = np.arange(5)
    bw = 0.15
    for idx, (ep_num, lbl, col) in enumerate(cases):
        row_idx = df.index[df["episode"] == ep_num][0]
        vals = [float(scores43.loc[row_idx, c]) for c in sub_cols]
        ax2.bar(xc + (idx - 2) * bw, vals, width=bw, color=col, alpha=0.88, label=lbl)
    ax2.set_xticks(xc)
    ax2.set_xticklabels(axis_names, fontsize=8.3)
    ax2.set_ylim(0, 134)
    ax2.set_ylabel("5개 물리 축 세부 점수 (0-100)", fontsize=9)
    ax2.set_title("C. 대표 5개 에피소드 5축 세부 진단 프로파일", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.2, frameon=True)

    fig.savefig(fig_dir / "fig6_q2_plus_zones_and_case_radar.png", dpi=220, bbox_inches="tight")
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
        "kicker": ParagraphStyle("kicker", parent=base["Normal"], fontName=bold, fontSize=8.5, textColor=RL_TEAL, spaceAfter=2),
        "title": ParagraphStyle("title", parent=base["Title"], fontName=bold, fontSize=17.0, leading=22.0, textColor=RL_DARK, alignment=0, spaceAfter=4),
        "sub": ParagraphStyle("sub", parent=base["Normal"], fontName=reg, fontSize=8.9, leading=12.6, textColor=RL_MUTED, spaceAfter=8),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName=bold, fontSize=12.2, leading=15.8, textColor=RL_EMERALD, spaceBefore=6, spaceAfter=3.5),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=bold, fontSize=10.1, leading=13.2, textColor=RL_DARK, spaceBefore=5, spaceAfter=2.5),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName=reg, fontSize=8.9, leading=13.2, textColor=RL_DARK, spaceAfter=3.8),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontName=reg, fontSize=8.7, leading=12.6, textColor=RL_DARK, leftIndent=10, firstLineIndent=-7, spaceAfter=2.2),
        "cap": ParagraphStyle("cap", parent=base["Normal"], fontName=reg, fontSize=7.7, leading=10.5, textColor=RL_MUTED, alignment=1, spaceBefore=2, spaceAfter=5),
        "box": ParagraphStyle("box", parent=base["Normal"], fontName=reg, fontSize=8.7, leading=12.8, textColor=RL_DARK),
        "tbl": ParagraphStyle("tbl", parent=base["Normal"], fontName=reg, fontSize=7.5, leading=9.8, textColor=RL_DARK),
        "tbl_b": ParagraphStyle("tbl_b", parent=base["Normal"], fontName=bold, fontSize=7.5, leading=9.8, textColor=RL_DARK),
        "tbl_h": ParagraphStyle("tbl_h", parent=base["Normal"], fontName=bold, fontSize=7.5, leading=9.8, textColor=colors.white),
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
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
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


def write_markdown_report(out_md: Path, ep_df: pd.DataFrame) -> None:
    s_best = ep_df[ep_df["label"] == 1].sort_values("q2_plus_score", ascending=False).iloc[0]
    s_low = ep_df[ep_df["label"] == 1].sort_values("q2_plus_score", ascending=True).iloc[0]
    f_low = ep_df[ep_df["label"] == 0].sort_values("q2_plus_score", ascending=True).iloc[0]
    f_high = ep_df[ep_df["label"] == 0].sort_values("q2_plus_score", ascending=False).iloc[0]

    formula_line = r"$$\text{Q2\_Plus} = 100 \times \Bigl(0.20\,u_{\text{approach}} + 0.35\,u_{K} + 0.25\,(0.65\,u_{E} + 0.35\,u_{\omega_{\text{place}}}) + 0.20\,u_{\text{gc}}\Bigr) \times \bigl(0.45 + 0.55\,u_{\text{onset}}\bigr)$$"
    log_unit = r"$\log(1+\text{J/kg})$"

    md = f"""# Alice M1 Sim (오른팔) 클러스터링 & 개량 수행 품질 메트릭(`Q2_Plus`) 최종 보고서

**한양대학교 ERICA 2026-2 머신러닝 IC-PBL (MMT3007)**  
**구성**: Problem 3 (2단 원인 설명 클러스터링) + Problem 4 (개량 순수 물리 품질 메트릭 `Q2_Plus`)  
**기준**: Dev 35편 고정 학습 · Held-out Test 8편 무누수 검증 · 129편 증강 안정성 검증  
**작성일**: 2026. 12. 14.

---

## 1. 전체 설계 방향

분류 모델(`F_QUIET 고정형`, Dev 35 5-fold 평균 균형 정확도 84.2%)과 연계하여, **“왜 실패했는가 / 얼마나 깔끔하게 수행했는가”**를 직관적으로 설명할 수 있도록 파이프라인을 다음과 같이 설계했습니다.

1. **클러스터링 (Problem 3) — 설명력 최우선 2단 구조 유지**
   - 성공·실패를 가리지 않고 전체 43편의 동작 패턴을 묶는 **통합 클러스터링(`J0 / J1 / J2`)**과, 실패 내부(`F0 / F1`)·성공 내부(`S0 / S1`)를 각각 세분화하는 **분리 클러스터링**을 병행합니다.
   - 각 군집이 실제 물리 단위(초, rad, J/kg)로 한 문장에 설명되도록 **6개 원시 물리량**을 그대로 사용하며, 데모 당일 새 CSV 1편에 즉시 군집을 배정할 수 있도록 **중심점 최근접 배정기(`joblib`)**를 고정 저장했습니다.
2. **수행 품질 메트릭 (Problem 4) — 기존 `Q2`의 직관성을 유지한 최소 개량(`Q2_Plus`)**
   - 기존 `Orig_Q2`(6피처 승법 페널티 공식)는 `J0 > J1 > J2` 및 `S0 > S1 > F1 > F0` 정렬과 분리폭(+33.4점)이 우수했으나, 접근 구간과 개방 회전 흔들림을 보지 못해 **Scene A AUC(0.765)**가 상대적으로 낮았습니다.
   - 여기에 **`approach_speed_maxabs`(접근 과속)**와 **`novel_omega_place_maxabs`(개방 회전 충격)** 딱 2개 물리 피처만 보완한 **`Q2_Plus`(8피처 순수 물리 공식)**를 설계하여, 원래 클러스터의 계층 정렬을 100% 보존하면서 **전체 AUC 0.898, Scene A +0.050, Scene B +0.023, Cohen's d 1.77, 증강 MAD 0.430**으로 모든 지표를 동시 개선했습니다.
   - 모든 정규화 분위수(`q05`, `q95`)는 **Dev 35편에만 엄격히 고정**하고, 분류기 확률 `P(success)`를 사용하지 않는 **독립적 물리 평가 지표**로 설계했습니다.

---

## 2. 선정된 피처와 물리적 근거 (총 8개)

| 단계 | 피처명 | 사용처 | 단위 | 우수 방향 | 물리적 의미 및 선정 이유 |
|---|---|---|---|---|---|
| **접근** | `approach_speed_maxabs` | **Q2_Plus 추가** | m/s | ↓ (낮을수록) | 팀원 `F_QUIET` 핵심 신호. Scene A 단일 최고 변별력(AUC 0.864). 접근 과속·충돌 위험 포착 |
| **파지** | `grasp_max_hand_closure` | 클러스터 + Q2_Plus | rad | ↓ (과닫힘 방지) | 파지 중 손 6축 최대 닫힘. 물체를 비정상적으로 쥐어짜거나 헛잡을수록 값 증가 |
| **운반** | `rep_hold_cancel` | 클러스터 + Q2_Plus | 비율(0~1) | ↑ (높을수록) | 유지 구간 관절 회전 상쇄율 $K$. 팔 관절이 서로 회전을 상쇄해 물체를 수평 유지하는 능력 |
| **운반** | `rep_hold_elbow_wrist` | 클러스터 + Q2_Plus | 상관(0~1) | ↑ (높을수록) | 팔꿈치-손목 속도 협응도 $C$. 운반 중 협응이 깨지면 물체 흔들림 유발 |
| **개방** | `rep_rel_tilt_deg` | 클러스터 전용 | ° | ↓ (참고) | 파지 대비 개방 시점 손바닥 상대 기울기(군집 자세 프로파일 해석용; 품질 점수 감점에는 미포함) |
| **개방** | `log_release_trans_energy` | 클러스터 + Q2_Plus | {log_unit} | ↓ (낮을수록) | 개방 중 손바닥 병진 운동에너지(`log1p` 변환으로 EP35 극단치 singleton 방지) |
| **개방** | `novel_omega_place_maxabs` | **Q2_Plus 추가** | rad/s | ↓ (낮을수록) | 놓기 구간 손바닥 최대 각속도. 병진에너지가 놓치는 Scene A의 **회전 충격** 보완 |
| **개방 게이트** | `palm_motion_onset_detected` & `relative_to_opening_complete_s` | 클러스터 + Q2_Plus | 0/1, s | 0 / ≥ 0 s | 손가락이 다 펴지기 전에 손바닥이 미리 이동했는지 여부 및 선행 시간(치명적 조기 이탈 결함) |

---

## 3. Problem 3 — 2단 클러스터링 결과 및 원인 해석

전처리: 6개 물리 피처에 `RobustScaler`(중앙값·IQR 기반) + `±2.5` winsorizing을 적용해 극단치가 1~2편짜리 이상치 군집을 만들지 않도록 방지했습니다. `K-Means / Ward / GMM × k` 격자 탐색에서 **Silhouette + Bootstrap ARI 안정성 + 최소 군집 크기(≥ 4)** 기준으로 최적 모델을 선정했습니다.

### 3.1 통합 클러스터링 (전체 N=43, 라벨 미사용, `Ward k=3`)

![통합 클러스터링 PCA 및 z-score 프로파일](figures/fig1_joint_clustering.png)

| 군집 | 인간 친화 라벨 | 편수 | 성공 / 실패 (성공률) | 장면 A / B | 조기이동 검출률 | 핵심 물리 프로파일 (원시 평균) | 대표 에피소드 |
|---|---|---:|---:|---:|---:|---|---|
| **J0** | **정상 · 안정 동작형** | 27 | 15 / 12 (**55.6%**) | 16 / 11 | 18.5% | `K=0.67`, `협응=0.70`, `닫힘=0.69 rad`, `이동시각=-0.08 s` | EP33, EP06, EP29 |
| **J1** | **운반 불안정 · 과닫힘형** | 10 | 2 / 8 (**20.0%**) | 2 / 8 | 0.0% | `K=0.53 (z=-1.46)`, `협응=0.43 (z=-1.22)`, `닫힘=0.81 rad (z=+1.44)` | EP48, EP45, EP23 |
| **J2** | **조기 이동 · 고충격 개방형** | 6 | 0 / 6 (**0.0%**) | 0 / 6 | **100.0%** | **개방 0.81초 전 이동(`z=-2.34`)**, `병진에너지 0.45 (z=+1.66)`, `닫힘 0.84 rad` | EP50, EP34, EP46 |

> **해석**: `J2`는 **6편 전원이 손을 다 펴기도 전에 0.81초 먼저 팔을 움직여 높은 병진 충격으로 물체를 넘어뜨린 100% 실패 군집**입니다. 반면 `J1`은 조기 이동은 없지만 운반 중 회전 상쇄(`K`)와 협응이 무너지고 과닫힘이 동반된 실패 유형입니다.

### 3.2 분리 클러스터링 (실패 N=26 `Ward k=2`, Boot ARI 0.897 / 성공 N=17 `KMeans k=2`)

![실패 및 성공 내부 분리 클러스터링](figures/fig2_split_clustering.png)

| 대상 | 군집 | 라벨 | 편수 | 장면 A / B | 조기이동률 | 물리적 특징 | 대표 에피소드 |
|---|---|---|---:|---:|---:|---|---|
| **실패 (N=26)** | **F0** | **명확 결함 실패** | 10 | 1 / 9 | **60.0%** | 과닫힘(`0.86 rad`), 조기이동(`-0.49 s`), 낮은 `K(0.55)`·`협응(0.43)`, 높은 에너지(`0.39`) | EP50, EP34, EP40 |
| **실패 (N=26)** | **F1** | **미세 · 경계 실패** | 16 | 8 / 8 | 31.3% | 거시 궤적은 정상(`K=0.63`, `닫힘=0.70 rad`)에 가까우나 착지·미세 접촉에서 전복 | EP29, EP18, EP37 |
| **성공 (N=17)** | **S0** | **정석 성공** | 10 | 8 / 2 | 0.0% | 높은 `K(0.68)`, 낮은 기울기(`32.5°`), 적정 닫힘(`0.67 rad`) | EP06, EP33, EP36 |
| **성공 (N=17)** | **S1** | **보정 · 과닫힘 성공** | 7 | 1 / 6 | 0.0% | 기울기(`38.8°`)와 닫힘(`0.75 rad`)이 크지만, 높은 협응(`0.81`)과 저충격 개방(`0.17`)으로 보상 성공 | EP30, EP15, EP49 |

### 3.3 통합 × 분리 군집 교차표 (계층 정합성 입증)

| 통합 \\ 분리 | **S0 (정석 성공)** | **S1 (보정 성공)** | **F1 (미세 실패)** | **F0 (명확 결함 실패)** | 합계 |
|---|---:|---:|---:|---:|---:|
| **J0 (정상·안정)** | **10** (100%) | 5 | 12 | **0** (0%) | 27 |
| **J1 (운반불안정)** | 0 | 2 | 4 | 4 | 10 |
| **J2 (조기이동·고충격)** | 0 | 0 | 0 | **6** (100%) | 6 |
| **합계** | 10 | 7 | 16 | 10 | 43 |

- 라벨 없이 묶은 `J2`가 100% `F0(명확 결함 실패)`에 대응되고, `J0`에는 `F0`가 단 한 편도 없으며 `S0(정석 성공)` 10편이 100% 포함됩니다. 이는 군집 구조가 우연이 아니라 실제 물리적 인과를 반영함을 입증합니다.

---

## 4. Problem 4 — 개량 수행 품질 메트릭 (`Q2_Plus`) 설계 및 최종 결과

### 4.1 최종 수식 (0~100점, Dev-35 고정 기준)

{formula_line}

- **4개 기본 축 (가중합 = 1.00)**: 접근 안정성(`0.20`) + 운반 회전 상쇄율 `K`(`0.35`) + 개방 병진·회전 안정성(`0.25`) + 파지·협응(`0.20`)
- **조기 이동 승법 게이트 (`0.45 + 0.55·u_onset`)**: 손이 열리기 전에 팔을 미리 움직이는 치명적 결함(`J2`) 발생 시 전체 점수를 최대 55% 감점.
- **무누수 고정 기준**: 모든 5~95백분위 정규화 경계(`q05`, `q95`)는 **Dev 35편에만 적합**하고 `artifacts/q2_plus_config.json`에 고정 저장합니다.

### 4.2 정량 성능 비교 (전부 Dev-35 고정 학습 기준)

![품질 메트릭 단계별 개량 효과](figures/fig3_q2_plus_comparison.png)

| 메트릭 | 전체 AUC (43) | Dev 35 AUC | Test 8 AUC | Scene A AUC | Scene B AUC | 성공−실패 차 | Cohen's d | Mann-Whitney p | 증강 MAD (↓) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 팀원 `Team_Process` | 0.633 | 0.682 | 0.312 | 0.691 | 0.603 | +4.8 | 0.59 | — | — |
| 팀원 `Team_Euclid` | 0.661 | 0.654 | 0.625 | 0.642 | 0.658 | +14.4 | 0.46 | — | — |
| 기존 `Orig_Q1_Linear` (6) | 0.876 | 0.846 | 1.000 | 0.753 | 0.926 | +27.5 | 1.55 | `2.0e-5` | 0.468 |
| 기존 `Orig_Q2_Mult` (6) | 0.876 | 0.843 | 1.000 | 0.765 | 0.926 | +33.4 | 1.72 | `2.0e-5` | 0.479 |
| 중간안 `Q2_App20` (7) | 0.880 | 0.846 | 1.000 | 0.765 | 0.934 | +32.4 | 1.73 | `1.5e-5` | 0.455 |
| **최종 개량 `Q2_Plus` (8)** | **0.898** | **0.874** | **1.000** | **0.815** | **0.949** | **+32.3** | **1.77** | **`6.5e-6`** | **0.430** |

### 4.3 원래 군집과의 단조 정렬 및 전체 43편 순위

![Q2_Plus 군집 정렬 및 43편 순위](figures/fig4_q2_plus_cluster_alignment_ranking.png)

- **통합 군집 단조 정렬 (`kw_p = 1.79e-5`)**: `J0 (74.1점) > J1 (51.3점) > J2 (21.2점)`
- **분리 군집 단조 정렬**: `S0 (85.4점) > S1 (74.6점) > F1 (60.3점) > F0 (29.9점)` — 모든 단계가 10~30점 간격으로 명확히 분리됩니다.
- **Held-out Test 8편 완벽 분리 (`AUC = 1.000`)**: 성공 4편(`EP21`, `EP12`, `EP15`, `EP30`)이 실패 4편(`EP26`, `EP16`, `EP38`, `EP25`)보다 전원 높은 점수를 기록했습니다.

### 4.4 대표 에피소드 진단 사례

| 구분 | 에피소드 | 실제 결과 | 군집 (통합/분리) | `Q2_Plus` 점수 | 상위 감점 요인 2개 진단 |
|---|---|---|---|---:|---|
| 최고 점수 성공 | **EP{int(s_best['episode']):02d}** ({s_best['split']}) | 성공 | {s_best['joint_cluster']} / {s_best['split_cluster']} | **{s_best['q2_plus_score']:.2f}** | {s_best['top2_weaknesses']} |
| 최저 점수 성공 (아슬아슬) | **EP{int(s_low['episode']):02d}** ({s_low['split']}) | 성공 | {s_low['joint_cluster']} / {s_low['split_cluster']} | **{s_low['q2_plus_score']:.2f}** | {s_low['top2_weaknesses']} |
| 최고 점수 실패 (미세 경계) | **EP{int(f_high['episode']):02d}** ({f_high['split']}) | 실패 | {f_high['joint_cluster']} / {f_high['split_cluster']} | **{f_high['q2_plus_score']:.2f}** | {f_high['top2_weaknesses']} |
| 최저 점수 실패 (명확 결함) | **EP{int(f_low['episode']):02d}** ({f_low['split']}) | 실패 | {f_low['joint_cluster']} / {f_low['split_cluster']} | **{f_low['q2_plus_score']:.2f}** | {f_low['top2_weaknesses']} |

---

## 5. 클러스터링 · 품질 점수 심층 해석

### 5.1 실패 원인의 3단 계층 구조와 `J0` 내부 실패 12편 해부

![실패 원인의 3단 계층 구조 및 J0 내부 실패 해부](figures/fig5_failure_hierarchy_and_j0_breakdown.png)

1. **`J2` (조기 이동 · 고충격, 6편, 성공 0%, 평균 21.2점)**: `EP34, 46, 50, 51, 53, 55` 전원(100%)이 손가락 개방 완료 평균 0.81초 전에 팔을 이동(`sub_onset_gate = 0~14점`)해 병진 충격으로 전복된 **실패 원인 1순위(제어 타이밍 동기화 실패)**입니다.
2. **`J1` (운반 불안정 · 과닫힘, 10편, 성공 20%, 평균 51.3점)**: 조기 이동은 없으나(`100점`) 운반 회전 상쇄율 `K` 붕괴(`EP25=0, EP40=0, EP23=0.7, EP47=4.9`)와 파지·협응 저하가 겹친 유형입니다. 같은 `J1` 안에서도 `EP48(54.17점)`·`EP49(69.65점)`는 마지막 개방이 부드러워(`67~74점`) 살아남은 **아슬아슬한 보정 성공(`S1`)**입니다.
3. **`J0` 내부 실패 12편의 두 갈래** (그림 5-B):
   - **숨은 단일 결함 실패 6편** (`EP38, 17, 13, 35, 37, 16`, 33.9~49.7점): 거시 자세는 `J0`에 묶였으나 **`Q2_Plus`가 접근 과속(`sub_approach = 0점`) 또는 조기 이동(`14~50점`)을 정확히 포착해 50점 미만으로 감점**했습니다.
   - **진짜 미세·경계 실패 6편** (`EP29, 18, 19, 42, 22, 11`, 69.5~84.1점): 관절 운동학만 보면 성공과 거의 동일한 수준으로, 관절 로그에 기록되지 않는 **외부 미세 접촉·초기 위치·바닥 마찰**에 의한 실패임을 역으로 입증합니다.

### 5.2 `Q2_Plus` 4구간 실패 위험도 · Test 8 마진 · 개량 교정 사례

![Q2_Plus 4구간 실패 위험도, Test 8 마진 및 대표 5사례 5축 분해](figures/fig6_q2_plus_zones_and_case_radar.png)

| 점수 구간 | 성공 / 실패 | 실패율 | 물리적 해석 및 실무 조치 |
|---|---:|---:|---|
| **0 ~ 40점 (치명적 붕괴)** | 0 / 9 | **100%** | `J2` 6편 전원 + 복합 결함(`EP25, 38, 40`) → 제어기 타이밍·속도 즉시 수정 대상 |
| **40 ~ 65점 (결함 경고)** | 1 / 10 | **91%** | `J1` 운반·파지 결함 및 숨은 조기이동/과속 실패 밀집 (유일 성공 `EP48 54.2점`) |
| **65 ~ 80점 (경계 · 보정)** | 6 / 3 | **33%** | `S1` 보정 성공(`EP52, 49, 30`)과 `F1` 미세 실패(`EP26, 29, 18`) 교차 구간 |
| **80 ~ 100점 (안정 · 정석)** | 10 / 4 | **29%** | `S0` 정석 성공 대다수 분포(`EP21 93.6점, EP36 92.2점, EP07 89.3점`) |

- **Held-out Test 8편 완벽 분리 (+11.6점 여유 마진, 그림 6-B)**: Dev 35편 고정 기준만으로 Test 8 성공 4편(`EP21 93.6`, `EP12 88.4`, `EP15 80.6`, `EP30 77.3`)과 실패 4편(`EP26 65.8`, `EP16 49.7`, `EP25 39.1`, `EP38 33.9`)을 **AUC 1.000**으로 분리했습니다.
- **기존 `Orig_Q2` 대비 구체적 교정 사례 (그림 6-C)**:
  - `EP52` (보정 성공): 기존 `82.56점` → **`73.83점`** (접근 과속 `64점` + 개방 회전 `58점` 반영해 과대평가 교정)
  - `EP38` (Test 8 실패): 기존 `41.09점` → **`33.94점`** (접근 과속 `0점` + 조기 이동 `14점` 동시 포착)
  - `EP42` · `EP11` (Scene A 실패): 병진 충격은 작았으나 개방 회전 각속도가 커 `87점대 → 84점대`로 하향 → Scene A AUC `0.765 → 0.815 (+0.050)` 달성.

---

## 6. 데모 당일 실행 안내

```bash
# 단일 테스트 CSV 추론 (군집 배정 + Q2_Plus 0~100점 + 상위 감점 요인 2개 출력)
python code/predict_sim_final_demo.py --csv path/to/test_episode.csv --artifacts artifacts

# 테스트 폴더 전체 일괄 추론 및 CSV 저장
python code/predict_sim_final_demo.py --dir path/to/test_folder --artifacts artifacts --out demo_scores.csv
```
"""
    out_md.write_text(md, encoding="utf-8")


def write_pdf_report(out_pdf: Path, fig_dir: Path, ep_df: pd.DataFrame) -> None:
    reg, bold = register_fonts()
    st = make_styles(reg, bold)

    s_best = ep_df[ep_df["label"] == 1].sort_values("q2_plus_score", ascending=False).iloc[0]
    s_low = ep_df[ep_df["label"] == 1].sort_values("q2_plus_score", ascending=True).iloc[0]
    f_low = ep_df[ep_df["label"] == 0].sort_values("q2_plus_score", ascending=True).iloc[0]
    f_high = ep_df[ep_df["label"] == 0].sort_values("q2_plus_score", ascending=False).iloc[0]

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="Alice M1 Sim Final Clustering & Q2_Plus Quality Metric Report",
    )
    story = []

    # ── PAGE 1: Design & Feature Selection ──
    story.append(Paragraph("2026 Fall MMT3007 Machine Learning IC-PBL  ·  Alice M1 Sim (Right Arm)", st["kicker"]))
    story.append(Paragraph("원인 설명형 2단 클러스터링 & 개량 품질 메트릭(Q2_Plus) 최종 보고서", st["title"]))
    story.append(Paragraph("설계 구조 · 피처 선정 근거 · 군집 해석 · Q2_Plus 최종 검증  |  Dev 35편 고정 학습 · Test 8편 무누수 검증", st["sub"]))

    story.append(
        callout_box(
            "<b>핵심 요약</b><br/>"
            "• <b>Problem 3 (2단 클러스터링)</b>: 6개 원시 물리량으로 전체 43편을 <b>J0(정상·안정, 56%) / J1(운반불안정·과닫힘, 20%) / "
            "J2(조기이동·고충격, 0%)</b>로 묶고, 실패(<b>F0 명확결함 / F1 미세경계</b>)와 성공(<b>S0 정석 / S1 보정</b>)을 별도 세분화하여 "
            "물리적 실패 원인을 명확히 설명합니다. (J2 = 100% F0, J0 = F0 0편 & S0 100%)<br/>"
            "• <b>Problem 4 (개량 품질 메트릭 Q2_Plus)</b>: 기존 Q2의 직관적 구조에 <b>접근 속력</b>과 <b>개방 회전 각속도</b> 2개 신호만 보완하여, "
            "분류기 확률 없이 <b>전체 AUC 0.898, Dev-35 0.874, Test-8 1.000, Scene A 0.815(+0.050), Scene B 0.949(+0.023), "
            "Cohen's d 1.77, 129편 증강 MAD 0.430</b>을 달성했습니다.",
            st,
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("1. 전체 파이프라인 설계 방식", st["h1"]))
    story.append(
        Paragraph(
            "본 파이프라인은 팀 분류기(<b>F_QUIET 고정형</b>, Dev-35 5-fold BA 84.2%)의 예측 결과와 독립적으로 동작하며, "
            "<b>(1) 어떤 유형의 동작·결함인가(Problem 3)</b>와 <b>(2) 물리적으로 얼마나 안정적이었는가(Problem 4)</b>에 답합니다. "
            "설계 원칙은 세 가지입니다: ① <b>해석 가능성 최우선</b>(합성 블랙박스 대신 실제 물리 단위 피처 사용), "
            "② <b>데이터 누수 차단</b>(정규화 기준값 q05·q95를 Dev 35편에만 고정), ③ <b>데모 즉시 실행</b>(단일 CSV 입력 시 재학습 없이 군집·점수·감점 요인 2개 출력).",
            st["body"],
        )
    )

    story.append(Paragraph("2. 피처 선정 및 물리적 근거 (원래 6피처 + 개량 2피처 = 총 8피처)", st["h1"]))
    story.append(
        make_table(
            ["단계", "피처명", "역할", "단위(우수)", "물리적 의미 및 선정 이유"],
            [
                ["접근", "approach_speed_maxabs", "Q2_Plus 추가", "m/s (↓)", "F_QUIET 핵심 신호. Scene A 단일 최고 AUC(0.864), 접근 과속 포착"],
                ["파지", "grasp_max_hand_closure", "군집+Q2_Plus", "rad (↓)", "파지 중 손 6축 최대 닫힘. 과닫힘·헛잡기 시 증가"],
                ["운반", "rep_hold_cancel", "군집+Q2_Plus", "0~1 (↑)", "유지 구간 관절 회전 상쇄율 K. 팔 관절이 물체 수평을 유지하는 정도"],
                ["운반", "rep_hold_elbow_wrist", "군집+Q2_Plus", "0~1 (↑)", "팔꿈치-손목 속도 협응 C. 운반 중 협응 붕괴 여부"],
                ["개방", "rep_rel_tilt_deg", "군집 해석용", "° (↓)", "파지 대비 개방 시점 손바닥 상대 기울기(품질 감점에는 미포함)"],
                ["개방", "log_release_trans_energy", "군집+Q2_Plus", "log J/kg (↓)", "개방 중 손바닥 병진 운동에너지(log1p로 극단치 singleton 방지)"],
                ["개방", "novel_omega_place_maxabs", "Q2_Plus 추가", "rad/s (↓)", "놓기 구간 최대 각속도. 병진에너지가 놓치는 회전 충격 보완"],
                ["개방 게이트", "palm_motion_onset (여부/시각)", "군집+Q2_Plus", "0/1, s (0/≥0)", "손가락 개방 완료 전 팔이 미리 이동했는지 여부 및 선행 시간"],
            ],
            [17 * mm, 41 * mm, 21 * mm, 19 * mm, 76 * mm],
            st,
            highlight_rows=[0, 6],
        )
    )

    # ── PAGE 2: Problem 3 Joint Clustering ──
    story.append(PageBreak())
    story.append(Paragraph("3. Problem 3 — 통합 클러스터링 (J0 / J1 / J2) 설계 및 해석", st["h1"]))
    story.append(
        Paragraph(
            "6개 원시 물리 피처에 <b>RobustScaler(중앙값·IQR) + ±2.5 winsorizing</b>을 적용해 극단치(EP03, EP11, EP35)가 "
            "1~2편짜리 이상치 군집을 만들지 않도록 처리했습니다. K-Means / Ward / GMM × k=3..5 비교에서 "
            "최소 군집 크기(≥4)와 Silhouette + Bootstrap ARI 기준으로 <b>Ward k=3</b>을 선정했고, "
            "데모 추론용으로 각 군집 중심점과의 최근접 거리 배정기(<code>final_clustering_q2plus.joblib</code>)를 저장했습니다.",
            st["body"],
        )
    )
    story.append(scaled_image(fig_dir / "fig1_joint_clustering.png", max_w=174 * mm, max_h=68 * mm))
    story.append(Paragraph("그림 1. 전체 43편 통합 클러스터링 PCA 분포 및 6개 원시 물리 피처 z-score 프로파일 (J0 / J1 / J2)", st["cap"]))

    story.append(
        make_table(
            ["군집", "해석 라벨", "편수", "성공률", "A / B", "조기이동", "핵심 물리 프로파일 (원시 평균)", "대표 에피소드"],
            [
                ["J0", "정상 · 안정 동작형", "27", "55.6%", "16 / 11", "18.5%", "K=0.67, 협응=0.70, 닫힘=0.69 rad, 이동=-0.08s", "EP33, EP06, EP29"],
                ["J1", "운반불안정·과닫힘형", "10", "20.0%", "2 / 8", "0.0%", "K=0.53(-1.46z), 협응=0.43(-1.22z), 닫힘=0.81(+1.44z)", "EP48, EP45, EP23"],
                ["J2", "조기이동·고충격형", "6", "0.0%", "0 / 6", "100.0%", "0.81s 조기이동(-2.34z), 에너지 0.45(+1.66z), 닫힘 0.84", "EP50, EP34, EP46"],
            ],
            [11 * mm, 32 * mm, 10 * mm, 13 * mm, 13 * mm, 14 * mm, 53 * mm, 28 * mm],
            st,
            highlight_rows=[2],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("• <b>J2 (성공 0%)</b>: 6편 전원이 손을 다 펴기 평균 0.81초 전에 팔을 움직여 병진 충격으로 전복된 <b>치명적 실패 메커니즘</b>.", st["bullet"]))
    story.append(Paragraph("• <b>J1 (성공 20%)</b>: 조기 이동은 없으나 운반 중 회전 상쇄(K)와 협응이 무너지고 과닫힘이 동반된 <b>운반·파지 결함 유형</b>.", st["bullet"]))
    story.append(Paragraph("• <b>J0 (성공 56%)</b>: 거시 궤적은 안정적이나 미세 접촉·착지 조건에 따라 성공/실패가 갈리는 구간 → 분리 클러스터링으로 세분화.", st["bullet"]))

    # ── PAGE 3: Problem 3 Split Clustering & Crosstab ──
    story.append(PageBreak())
    story.append(Paragraph("4. 성공·실패 분리 클러스터링 (F0/F1 & S0/S1) 및 계층 교차 검증", st["h1"]))
    story.append(scaled_image(fig_dir / "fig2_split_clustering.png", max_w=174 * mm, max_h=64 * mm))
    story.append(Paragraph("그림 2. (좌) 실패 26편 내부 분리 군집(F0/F1, Ward k=2, Boot ARI 0.897)  (우) 성공 17편 내부 분리 군집(S0/S1, KMeans k=2)", st["cap"]))

    story.append(Paragraph("4.1 분리 군집별 원인 및 동작 특성", st["h2"]))
    story.append(
        make_table(
            ["대상", "군집", "해석 라벨", "편수", "A/B", "물리적 특징 요약", "대표 에피소드"],
            [
                ["실패(26)", "F0", "명확 결함 실패", "10", "1/9", "조기이동 60%(-0.49s), 과닫힘 0.86 rad, K=0.55, 에너지 0.39", "EP50, EP34, EP40"],
                ["실패(26)", "F1", "미세·경계 실패", "16", "8/8", "K=0.63, 닫힘 0.70 rad로 정상 근접. 착지·미세 접촉에서 전복", "EP29, EP18, EP37"],
                ["성공(17)", "S0", "정석 성공", "10", "8/2", "높은 K(0.68), 낮은 기울기(32.5°), 적정 닫힘(0.67 rad)", "EP06, EP33, EP36"],
                ["성공(17)", "S1", "보정·과닫힘 성공", "7", "1/6", "기울기(38.8°)·닫힘(0.75) 크나 높은 협응(0.81)·저충격으로 보상", "EP30, EP15, EP49"],
            ],
            [16 * mm, 11 * mm, 28 * mm, 10 * mm, 11 * mm, 70 * mm, 28 * mm],
            st,
            highlight_rows=[0, 2],
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("4.2 통합 군집(J) × 분리 군집(S/F) 교차표 — 물리적 계층 일관성", st["h2"]))
    story.append(
        make_table(
            ["통합 \\ 분리", "S0 (정석 성공)", "S1 (보정 성공)", "F1 (미세 실패)", "F0 (명확 결함 실패)", "합계"],
            [
                ["J0 (정상 · 안정)", "10 (S0 100%)", "5", "12", "0 (F0 0%)", "27"],
                ["J1 (운반불안정·과닫힘)", "0", "2", "4", "4", "10"],
                ["J2 (조기이동·고충격)", "0", "0", "0", "6 (F0 100%)", "6"],
                ["합계", "10", "7", "16", "10", "43"],
            ],
            [42 * mm, 28 * mm, 26 * mm, 26 * mm, 34 * mm, 18 * mm],
            st,
            highlight_rows=[0, 2],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(
        Paragraph(
            "정답 라벨을 전혀 쓰지 않은 통합 군집에서 <b>J2가 100% 명확 결함 실패(F0)</b>와 일치하고, "
            "<b>J0에는 F0가 0편이며 정석 성공(S0) 10편이 전원 포함</b>됩니다. 이는 군집이 단순 통계 분할이 아닌 실제 물리 인과를 포착했음을 보여 줍니다.",
            st["body"],
        )
    )

    # ── PAGE 4: Problem 4 Q2_Plus Formula & Validation ──
    story.append(PageBreak())
    story.append(Paragraph("5. Problem 4 — 개량 수행 품질 메트릭 (Q2_Plus) 설계 및 검증", st["h1"]))
    story.append(
        callout_box(
            "<b>최종 개량 공식 Q2_Plus (0~100점 · 분류기 확률 미사용 · Dev-35 고정 기준)</b><br/>"
            "Q2_Plus = 100 × [ 0.20·u_approach + 0.35·u_K + 0.25·(0.65·u_E + 0.35·u_ω_place) + 0.20·u_gc ] × (0.45 + 0.55·u_onset)<br/>"
            "<font size='7.8' color='#546E7A'>※ 기존 Orig_Q2(6피처)에 접근 안정성(u_approach)과 개방 회전 충격(u_ω_place) 2개 신호만 추가. "
            "조기 이동 결함 시 최대 55% 승법 페널티 적용.</font>",
            st,
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(scaled_image(fig_dir / "fig3_q2_plus_comparison.png", max_w=174 * mm, max_h=64 * mm))
    story.append(Paragraph("그림 3. (A) 팀원·기존·개량 품질 메트릭 AUC 비교  (B) 성공−실패 Cohen's d vs 129편 증강 MAD", st["cap"]))

    story.append(Paragraph("5.1 베이스라인 대비 최종 정량 비교 (전부 Dev 35편 고정 적합 기준)", st["h2"]))
    story.append(
        make_table(
            ["메트릭", "전체 AUC", "Dev 35", "Test 8", "Scene A", "Scene B", "Gap", "Cohen's d", "MW p", "증강MAD(↓)"],
            [
                ["팀원 Process", "0.633", "0.682", "0.312", "0.691", "0.603", "+4.8", "0.59", "—", "—"],
                ["팀원 Euclid", "0.661", "0.654", "0.625", "0.642", "0.658", "+14.4", "0.46", "—", "—"],
                ["기존 Q1 Linear(6)", "0.876", "0.846", "1.000", "0.753", "0.926", "+27.5", "1.55", "2.0e-5", "0.468"],
                ["기존 Q2 Mult(6)", "0.876", "0.843", "1.000", "0.765", "0.926", "+33.4", "1.72", "2.0e-5", "0.479"],
                ["중간안 +접근(7)", "0.880", "0.846", "1.000", "0.765", "0.934", "+32.4", "1.73", "1.5e-5", "0.455"],
                ["최종 Q2_Plus(8)", "0.898", "0.874", "1.000", "0.815", "0.949", "+32.3", "1.77", "6.5e-6", "0.430"],
            ],
            [30 * mm, 16 * mm, 14 * mm, 14 * mm, 16 * mm, 16 * mm, 14 * mm, 17 * mm, 16 * mm, 21 * mm],
            st,
            highlight_rows=[5],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("• <b>모든 축 동시 향상</b>: 기존 Q2 대비 전체 AUC <b>0.876 → 0.898 (+0.022)</b>, Scene A <b>+0.050</b>, Scene B <b>+0.023</b>, Cohen's d <b>1.72 → 1.77</b>.", st["bullet"]))
    story.append(Paragraph("• <b>무누수 일반화 & 노이즈 강건성</b>: Dev-35 고정 기준으로 Test-8 <b>AUC 1.000</b>, 129편 증강 MAD <b>0.430점</b>(기존 대비 10.2% 개선).", st["bullet"]))

    # ── PAGE 5: Deep Interpretation 1 (Failure Hierarchy & J0 Breakdown) ──
    story.append(PageBreak())
    story.append(Paragraph("6. 심층 해석 ① — 실패 원인의 3단 계층과 J0 내부 실패 해부", st["h1"]))
    story.append(scaled_image(fig_dir / "fig5_failure_hierarchy_and_j0_breakdown.png", max_w=174 * mm, max_h=68 * mm))
    story.append(Paragraph("그림 5. (A) 실패 원인 3단 계층 구조(J2→J1→J0)  (B) J0 내부 실패 12편의 5축 해부(숨은 단일결함 6 vs 미세접촉 6)", st["cap"]))

    story.append(Paragraph("• <b>1순위 구조적 결함 — J2 (6편, 성공 0%, 평균 21.2점)</b>: EP34·46·50·51·53·55 전원(100%)이 손가락 개방 완료 평균 0.81초 전에 팔을 이동(게이트 0~14점)해 병진 충격으로 전복. 제어기 타이밍 동기화로 즉시 제거 가능한 실패.", st["bullet"]))
    story.append(Paragraph("• <b>2순위 운반·파지 결함 — J1 (10편, 성공 20%, 평균 51.3점)</b>: 조기 이동은 없으나(100점) 운반 상쇄율 K 붕괴(EP25·40=0점, EP23=0.7점)와 과닫힘 발생. 같은 J1 내 성공 2편(EP48 54.2점, EP49 69.7점)은 개방이 부드러워(67~74점) 살아남은 '보정 성공(S1)'.", st["bullet"]))
    story.append(Paragraph("• <b>J0 내부 실패 12편의 두 갈래 (그림 5-B)</b>: ① <b>숨은 단일 결함 6편</b>(EP38·17·13·35·37·16)은 Q2_Plus가 접근 과속(0점) 또는 조기 이동(14~50점)을 포착해 34~50점으로 정확히 감점. ② <b>진짜 미세·경계 실패 6편</b>(EP29·18·19·42·22·11, 70~84점)은 관절 궤적상 성공과 유사하여, 로그 미관측 외부 접촉·촉각 요인에 의한 실패임을 역증명.", st["bullet"]))

    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph("7. 심층 해석 ② — Q2_Plus 4구간 실패 위험도 · Test 8 마진 · 5축 사례", st["h1"]))
    story.append(scaled_image(fig_dir / "fig6_q2_plus_zones_and_case_radar.png", max_w=174 * mm, max_h=72 * mm))
    story.append(Paragraph("그림 6. (A) 점수 4구간별 실패율  (B) Held-out Test 8편 +11.6점 안전 마진  (C) 대표 5사례 5축 세부 진단", st["cap"]))

    story.append(Paragraph("• <b>점수 구간별 실패 위험도</b>: 0~40점(9/9, <b>100% 실패</b>) → 40~65점(10/11, <b>91% 실패</b>, 유일 성공 EP48) → 65~80점(3/9, 33% 실패) → 80~100점(4/14, 29% 실패). 65점 미만에서 실패율 95%로 직관적 위험 경보로 기능.", st["bullet"]))
    story.append(Paragraph("• <b>Test 8 완벽 분리 & 개량 교정 효과</b>: Dev-35 고정 기준만으로 Test 8 성공 최하위(EP30 77.3점)와 실패 최상위(EP26 65.8점) 사이에 <b>+11.6점 여유 마진</b> 확보. 기존 Q2가 과대평가한 EP52(82.6→73.8)와 접근과속 실패 EP38(41.1→33.9)을 정확히 교정.", st["bullet"]))

    # ── PAGE 6: Cluster Alignment, Case Studies & Demo Guide ──
    story.append(PageBreak())
    story.append(Paragraph("8. 군집-품질 정합성, 대표 사례 및 데모 실행 안내", st["h1"]))
    story.append(scaled_image(fig_dir / "fig4_q2_plus_cluster_alignment_ranking.png", max_w=174 * mm, max_h=92 * mm))
    story.append(Paragraph("그림 4. (A) 통합 군집 정렬 J0>J1>J2  (B) 분리 군집 정렬 S0>S1>F1>F0  (C) 전체 43편 Q2_Plus 순위 (빗금=Test 8)", st["cap"]))

    story.append(Paragraph("8.1 대표 에피소드 진단 사례 (점수 + 감점 요인 2개)", st["h2"]))
    story.append(
        make_table(
            ["구분", "에피소드", "결과", "군집", "Q2_Plus", "상위 감점 요인 2개 진단"],
            [
                ["최고 정석 성공", f"EP{int(s_best['episode']):02d} ({s_best['split']})", "성공", f"{s_best['joint_cluster']}/{s_best['split_cluster']}", f"{s_best['q2_plus_score']:.2f}", str(s_best["top2_weaknesses"])],
                ["아슬아슬 성공", f"EP{int(s_low['episode']):02d} ({s_low['split']})", "성공", f"{s_low['joint_cluster']}/{s_low['split_cluster']}", f"{s_low['q2_plus_score']:.2f}", str(s_low["top2_weaknesses"])],
                ["미세 경계 실패", f"EP{int(f_high['episode']):02d} ({f_high['split']})", "실패", f"{f_high['joint_cluster']}/{f_high['split_cluster']}", f"{f_high['q2_plus_score']:.2f}", str(f_high["top2_weaknesses"])],
                ["최악 복합 실패", f"EP{int(f_low['episode']):02d} ({f_low['split']})", "실패", f"{f_low['joint_cluster']}/{f_low['split_cluster']}", f"{f_low['q2_plus_score']:.2f}", str(f_low["top2_weaknesses"])],
            ],
            [24 * mm, 26 * mm, 12 * mm, 18 * mm, 16 * mm, 78 * mm],
            st,
            highlight_rows=[0, 3],
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(
        callout_box(
            "<b>데모 당일 단일 CSV 즉시 추론 (재학습 없음)</b><br/>"
            "<code>python code/predict_sim_final_demo.py --csv path/to/test_episode.csv --artifacts artifacts</code><br/>"
            "→ 고정된 <code>artifacts/final_clustering_q2plus.joblib</code> 및 <code>artifacts/q2_plus_config.json</code>을 불러와 "
            "<b>통합 군집 라벨(J0/J1/J2) + Q2_Plus 점수(0~100) + 5개 세부 점수 + 상위 감점 요인 2개</b>를 즉시 출력합니다.",
            st,
        )
    )

    doc.build(story)


def write_readme(out_readme: Path) -> None:
    text = """# Alice M1 Sim Final Clustering & Q2_Plus Quality Metric Package

원래 `sim_right`의 **설명력이 가장 뛰어난 2단 클러스터링(`J0/J1/J2` + `S0/S1/F1/F0`)**을 그대로 유지하고, 품질 점수만 **2개 핵심 물리 신호(`approach_speed_maxabs`, `novel_omega_place_maxabs`)로 개량한 `Q2_Plus`**를 적용한 최종 제출/공유 패키지입니다.

## 폴더 구성

```text
Alice_M1_Sim_Final_Clustering_Q2Plus_Package/
├── README.md
├── Alice_M1_Sim_Final_Report.md                     # 상세 설명 보고서 (Markdown)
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
"""
    out_readme.write_text(text, encoding="utf-8")


def main() -> None:
    if PKG_DIR.exists():
        shutil.rmtree(PKG_DIR)
    for sub in ("figures", "data", "artifacts", "code"):
        (PKG_DIR / sub).mkdir(parents=True, exist_ok=True)

    # Load unified data
    df = pd.read_csv(FEAT43_CSV)
    df["episode"] = df["episode"].astype(int)
    df["label"] = df["label"].astype(int)
    df["log_release_trans_energy"] = np.log1p(np.maximum(df["rep_release_trans_energy"].to_numpy(float), 0.0))

    orig_c = pd.read_csv(ORIG_CLUST_DIR / "episode_cluster_assignments.csv")[["episode", "joint_cluster", "split_cluster"]]
    df = df.merge(orig_c, on="episode", how="left")

    oof = pd.read_csv(TEAM_DIR / "oof_predictions.csv")
    dev_ids = sorted(oof[(oof["plan"] == "team") & (oof["model"] == "Quiet")]["id"].str.replace("S", "").astype(int).unique().tolist())
    df["split"] = np.where(df["episode"].isin(dev_ids), "dev35", "test8")

    q_team = pd.read_csv(TEAM_DIR / "quality.csv")
    q_team["episode"] = q_team["id"].str.replace("S", "").astype(int)
    df = df.merge(q_team[["episode", "process", "euclid"]], on="episode", how="left")

    y = df["label"].to_numpy(int)
    sa = (df["episode"] <= 24).to_numpy()
    sb = ~sa
    dev_m = (df["split"] == "dev35").to_numpy()
    test_m = ~dev_m

    # Fit Q2_Plus normalization strictly on Dev-35
    q_params = fit_q_params(df[dev_m])
    scores43 = compute_scores(df, q_params)
    scores43["Team_Process"] = df["process"].to_numpy(float)
    scores43["Team_Euclid"] = df["euclid"].to_numpy(float)

    # Extract 129 augmented episodes for stability check
    print("Extracting features on 129 augmented copies for Q2_Plus stability check...")
    aug_rows = []
    for split_name in ("development", "test"):
        for lbl_name, lbl in [("success", 1), ("fail", 0)]:
            for p in sorted((AUG_ROOT / split_name / lbl_name).glob("*.csv")):
                if p.name.startswith("._"):
                    continue
                m = re.search(r"episode_(\d+)_aug(\d+)", p.name)
                row = {"episode": int(m.group(1)), "label": lbl}
                row.update(extract_all_features_for_csv(p))
                aug_rows.append(row)
    aug_df = pd.DataFrame(aug_rows)
    aug_df["log_release_trans_energy"] = np.log1p(np.maximum(aug_df["rep_release_trans_energy"].to_numpy(float), 0.0))
    aug_scores = compute_scores(aug_df, q_params)

    # Benchmark table
    jc = df["joint_cluster"].to_numpy()
    sc = df["split_cluster"].to_numpy()
    comp_rows = []
    for col in ("Team_Process", "Team_Euclid", "Orig_Q1_Linear", "Orig_Q2_Mult", "Q2_App20_7feat", "Q2_Plus_8feat"):
        s = scores43[col].to_numpy(float)
        s1, s0 = s[y == 1], s[y == 0]
        _, pmw = mannwhitneyu(s1, s0, alternative="greater")
        _, pkw = kruskal(s[jc == "J0"], s[jc == "J1"], s[jc == "J2"])
        j_m = [float(s[jc == k].mean()) for k in ("J0", "J1", "J2")]
        s_m = [float(s[sc == k].mean()) for k in ("S0", "S1", "F1", "F0")]
        if col in aug_scores.columns:
            mad = float(pd.DataFrame({"ep": aug_df["episode"], "v": aug_scores[col].to_numpy(float)}).groupby("ep")["v"].apply(lambda g: np.mean(np.abs(g - g.mean()))).mean())
        else:
            mad = np.nan
        comp_rows.append({
            "metric": col,
            "mean_succ": float(s1.mean()),
            "mean_fail": float(s0.mean()),
            "gap": float(s1.mean() - s0.mean()),
            "cohen_d": cohen_d(s1, s0),
            "auc_all": float(roc_auc_score(y, s)),
            "auc_dev35": float(roc_auc_score(y[dev_m], s[dev_m])),
            "auc_test8": float(roc_auc_score(y[test_m], s[test_m])),
            "auc_scene_A": float(roc_auc_score(y[sa], s[sa])),
            "auc_scene_B": float(roc_auc_score(y[sb], s[sb])),
            "mw_p": float(pmw),
            "J0_mean": j_m[0],
            "J1_mean": j_m[1],
            "J2_mean": j_m[2],
            "S0_mean": s_m[0],
            "S1_mean": s_m[1],
            "F1_mean": s_m[2],
            "F0_mean": s_m[3],
            "j_monotonic": j_m[0] > j_m[1] > j_m[2],
            "s_monotonic": s_m[0] > s_m[1] > s_m[2] > s_m[3],
            "kw_p": float(pkw),
            "aug_within_mad": mad,
        })
    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(PKG_DIR / "data" / "quality_q2plus_benchmark.csv", index=False)

    # Save per-episode results
    ep_df = pd.DataFrame({
        "episode": df["episode"],
        "split": df["split"],
        "scene": np.where(sa, "A", "B"),
        "label": df["label"],
        "joint_cluster": df["joint_cluster"],
        "split_cluster": df["split_cluster"],
        "orig_q2_score": scores43["Orig_Q2_Mult"].round(2),
        "q2_plus_score": scores43["Q2_Plus_8feat"].round(2),
        "sub_approach": scores43["sub_approach"].round(1),
        "sub_cancel_K": scores43["sub_cancel_K"].round(1),
        "sub_release_E_omega": scores43["sub_release_E_omega"].round(1),
        "sub_grip_coord": scores43["sub_grip_coord"].round(1),
        "sub_onset_gate": scores43["sub_onset_gate"].round(1),
    })
    ep_df["top2_weaknesses"] = scores43.apply(diagnose_top2, axis=1)
    ep_df.to_csv(PKG_DIR / "data" / "episode_final_q2plus_results.csv", index=False)

    # Copy original clustering profiles & crosstab & figures
    for name in ("joint_cluster_profiles.csv", "split_fail_profiles.csv", "split_success_profiles.csv", "crosstab_joint_vs_split.csv"):
        shutil.copy2(ORIG_CLUST_DIR / name, PKG_DIR / "data" / name)
    for name in ("fig1_joint_clustering.png", "fig2_split_clustering.png"):
        shutil.copy2(ORIG_CLUST_DIR / name, PKG_DIR / "figures" / name)

    # Build deployable nearest-centroid wrapper for original J0/J1/J2 clustering
    arr_c = df[ORIG_CLUSTER_COLS].to_numpy(float)
    med = np.median(arr_c, axis=0)
    iqr = np.percentile(arr_c, 75, axis=0) - np.percentile(arr_c, 25, axis=0)
    scale = np.where(iqr > 1e-6, iqr / 1.349, np.maximum(np.std(arr_c, axis=0), 1e-6))
    z_all = np.clip((arr_c - med) / scale, -2.5, 2.5)
    centroids = {k: z_all[jc == k].mean(axis=0).tolist() for k in ("J0", "J1", "J2")}
    joblib.dump(
        {
            "cluster_cols": ORIG_CLUSTER_COLS,
            "scaler_med": med.tolist(),
            "scaler_scale": scale.tolist(),
            "clip": 2.5,
            "joint_centroids": centroids,
        },
        PKG_DIR / "artifacts" / "final_clustering_q2plus.joblib",
    )
    (PKG_DIR / "artifacts" / "q2_plus_config.json").write_text(
        json.dumps(
            {
                "metric_name": "Q2_Plus_8feat",
                "fit_split": "dev35",
                "dev35_episodes": dev_ids,
                "formula": "100 * (0.20*u_approach + 0.35*u_K + 0.25*(0.65*u_E + 0.35*u_omega_place) + 0.20*u_gc) * (0.45 + 0.55*u_onset)",
                "uses_classifier_probability": False,
                "dev35_norm_params": q_params,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Generate new figures
    make_figures(df, scores43, comp_df, PKG_DIR / "figures")

    # Copy code
    shutil.copy2(ROOT / "ml" / "run_sim_right_final_q2plus.py", PKG_DIR / "code" / "run_sim_right_final_q2plus.py")
    shutil.copy2(ROOT / "ml" / "predict_sim_final_demo.py", PKG_DIR / "code" / "predict_sim_final_demo.py")

    # Generate README, MD report, PDF report
    write_readme(PKG_DIR / "README.md")
    write_markdown_report(PKG_DIR / "Alice_M1_Sim_Final_Report.md", ep_df)
    write_pdf_report(PKG_DIR / "Alice_M1_Sim_Final_Report.pdf", PKG_DIR / "figures", ep_df)

    # Zip package
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(PKG_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, f"{PKG_DIR.name}/{fp.relative_to(PKG_DIR).as_posix()}")

    print("\n=== FINAL QUALITY BENCHMARK (DEV-35 FIXED) ===")
    print(comp_df[["metric", "auc_all", "auc_dev35", "auc_test8", "auc_scene_A", "auc_scene_B", "gap", "cohen_d", "aug_within_mad"]].round(3).to_string(index=False))
    print(f"\nPackage folder: {PKG_DIR}")
    print(f"ZIP archive:    {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024:.1f} KB)")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        print(f"Total files:    {len(zf.namelist())}")


if __name__ == "__main__":
    main()
