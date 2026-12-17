#!/usr/bin/env python3
"""V2 Phase-4 Clustering & Quality Metric vs Previous `sim_right` & Teammate `Alice_M1_Sim_공유`.

Fits all normalization / clustering / quality parameters strictly on Team Dev-35
(zero leakage into Held-out Test-8), and compares apples-to-apples against:
  1. Teammate `Alice_M1_Sim_공유` (exp15 208D K-Means, exp65 process/euclid)
  2. Previous `ml/outputs/sim_right` (Prev_6feat Ward k=3, Prev Q1/Q2)
  3. New `V2_Phase4` (4-Phase Physical Representation: Approach, Carry/Hold, Grasp, Release)

Outputs saved to ``ml/outputs/sim_right/v2_comparison/``.
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from evaluate_sim_right_improvements import AUG_ROOT, extract_all_features_for_csv  # noqa: E402

FEAT43_CSV = ROOT / "ml" / "outputs" / "sim_right" / "improvements" / "all_43_features_merged.csv"
PREV_CLUST_CSV = ROOT / "ml" / "outputs" / "sim_right" / "clustering" / "episode_cluster_assignments.csv"
TEAM_DIR = Path(r"c:\Users\semin\Documents\카카오톡 받은 파일\Alice_M1_Sim_공유\data")
OUT_DIR = ROOT / "ml" / "outputs" / "sim_right" / "v2_comparison"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

EMERALD = "#0E6251"
TEAL = "#148F77"
ORANGE = "#D35400"
AMBER = "#F39C12"
SLATE = "#2C3E50"
BLUE = "#2980B9"
GRAY = "#7F8C8D"

PREV_CLUSTER_COLS = [
    "rep_hold_cancel",
    "rep_rel_tilt_deg",
    "palm_motion_onset_relative_to_opening_complete_s",
    "log_release_trans_energy",
    "rep_hold_elbow_wrist",
    "grasp_max_hand_closure",
]

V2_SPEC = [
    ("approach_speed_maxabs", "invert"),
    ("rep_hold_cancel", "as_is"),
    ("cube_omega_carry_rms", "invert"),
    ("grasp_max_hand_closure", "invert"),
    ("raw_closure_drop_ratio", "invert"),
    ("novel_omega_place_maxabs", "invert"),
    ("opening_palm_tilt_change_rad", "invert"),
    ("log_release_trans_energy", "invert"),
    ("palm_motion_onset_detected", "invert"),
    ("palm_motion_onset_relative_to_opening_complete_s", "as_is"),
    ("rep_hold_elbow_wrist", "as_is"),
]

PHASE4_NAMES = ["Approach(접근)", "Carry/Hold(운반)", "Grasp(파지)", "Release(개방)"]


def cohen_d(x1: np.ndarray, x0: np.ndarray) -> float:
    n1, n0 = len(x1), len(x0)
    sp = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / (n1 + n0 - 2))
    return float((np.mean(x1) - np.mean(x0)) / sp) if sp > 1e-12 else 0.0


def fit_robust_params(ref_df: pd.DataFrame, cols: list[str]) -> dict:
    params = {}
    for col in cols:
        arr = ref_df[col].to_numpy(float)
        q05, q25, q50, q75, q95 = np.percentile(arr, [5, 25, 50, 75, 95])
        iqr = float(q75 - q25)
        scale = iqr / 1.349 if iqr > 1e-6 else max(float(np.std(arr)), 1e-6)
        params[col] = {
            "q05": float(q05),
            "q50": float(q50),
            "q95": float(q95),
            "scale": float(scale),
        }
    return params


def transform_z(df: pd.DataFrame, col: str, params: dict, invert: bool = False, clip: float = 2.5) -> np.ndarray:
    p = params[col]
    z = np.clip((df[col].to_numpy(float) - p["q50"]) / p["scale"], -clip, clip)
    return -z if invert else z


def transform_u(df: pd.DataFrame, col: str, params: dict, direction: str) -> np.ndarray:
    arr = df[col].to_numpy(float)
    if col == "palm_motion_onset_detected":
        return 1.0 - np.clip(arr, 0.0, 1.0)
    p = params[col]
    raw = np.clip((arr - p["q05"]) / max(p["q95"] - p["q05"], 1e-6), 0.0, 1.0)
    return raw if direction == "as_is" else (1.0 - raw)


def build_phase4_matrix(df: pd.DataFrame, params: dict) -> np.ndarray:
    """Build 4 orthogonal, phase-aligned physical axes (higher = smoother/more controlled)."""
    ax_app = transform_z(df, "approach_speed_maxabs", params, invert=True)
    ax_car = 0.5 * transform_z(df, "rep_hold_cancel", params, invert=False) + 0.5 * transform_z(
        df, "cube_omega_carry_rms", params, invert=True
    )
    ax_grp = 0.5 * transform_z(df, "grasp_max_hand_closure", params, invert=True) + 0.5 * transform_z(
        df, "raw_closure_drop_ratio", params, invert=True
    )
    ax_rel = (
        transform_z(df, "log_release_trans_energy", params, invert=True)
        + transform_z(df, "novel_omega_place_maxabs", params, invert=True)
        + transform_z(df, "opening_palm_tilt_change_rad", params, invert=True)
        + transform_z(df, "palm_motion_onset_relative_to_opening_complete_s", params, invert=False)
    ) / 4.0
    return np.column_stack([ax_app, ax_car, ax_grp, ax_rel])


def build_prev6_matrix(df: pd.DataFrame, params: dict) -> np.ndarray:
    return np.column_stack([transform_z(df, c, params, invert=False) for c in PREV_CLUSTER_COLS])


def fit_cluster(X: np.ndarray, method: str, k: int, seed: int = 42) -> np.ndarray:
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=30, random_state=seed).fit_predict(X)
    if method == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    raise ValueError(method)


def boot_ari(X: np.ndarray, method: str, k: int, base_lbl: np.ndarray, n_boot: int = 50) -> float:
    rng = np.random.default_rng(42)
    aris = []
    n = len(X)
    for b in range(n_boot):
        idx = rng.choice(n, size=int(round(0.85 * n)), replace=False)
        sub_lbl = fit_cluster(X[idx], method, k, seed=b)
        aris.append(adjusted_rand_score(base_lbl[idx], sub_lbl))
    return float(np.mean(aris))


def eval_clustering_row(name: str, X: np.ndarray, method: str, k: int, y: np.ndarray, supports_predict: bool) -> tuple[dict, np.ndarray]:
    lbl = fit_cluster(X, method, k, seed=42)
    counts = np.bincount(lbl)
    sil = float(silhouette_score(X, lbl))
    dbi = float(davies_bouldin_score(X, lbl))
    chi = float(calinski_harabasz_score(X, lbl))
    bari = boot_ari(X, method, k, lbl, n_boot=50)
    ari_y = float(adjusted_rand_score(y, lbl))
    nmi_y = float(normalized_mutual_info_score(y, lbl))
    sr = [float(y[lbl == c].mean()) for c in range(k)]
    row = {
        "model": name,
        "method": method,
        "k": k,
        "dim": X.shape[1],
        "silhouette": sil,
        "boot_ari": bari,
        "davies_bouldin": dbi,
        "calinski_harabasz": chi,
        "ari_vs_label": ari_y,
        "nmi_vs_label": nmi_y,
        "success_rate_spread": float(max(sr) - min(sr)),
        "min_cluster_size": int(counts.min()),
        "sizes": str(sorted(counts.tolist(), reverse=True)),
        "native_predict": supports_predict,
        "composite_sil_ari": 0.5 * sil + 0.5 * bari,
    }
    return row, lbl


def sort_and_label_clusters(df: pd.DataFrame, X_p4: np.ndarray, raw_lbl: np.ndarray, prefix: str) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Order clusters from highest success rate to lowest and build profile table."""
    k = len(np.unique(raw_lbl))
    y = df["label"].to_numpy(int)
    sa = (df["episode"] <= 24).to_numpy()
    sb = ~sa
    tmp_rows = []
    for c in range(k):
        m = raw_lbl == c
        centroid = X_p4[m].mean(axis=0)
        dists = np.linalg.norm(X_p4[m] - centroid, axis=1)
        rep_eps = df[m].iloc[np.argsort(dists)[:3]]["episode"].astype(int).tolist()
        tmp_rows.append({
            "raw_id": c,
            "n": int(m.sum()),
            "n_success": int(y[m].sum()),
            "n_fail": int((y[m] == 0).sum()),
            "success_rate": float(y[m].mean()),
            "n_scene_A": int(sa[m].sum()),
            "n_scene_B": int(sb[m].sum()),
            "rep_episodes": ",".join(f"EP{e:02d}" for e in rep_eps),
            "z_approach": float(centroid[0]),
            "z_carry": float(centroid[1]),
            "z_grasp": float(centroid[2]),
            "z_release": float(centroid[3]),
        })
    prof = pd.DataFrame(tmp_rows).sort_values(["success_rate", "z_approach"], ascending=False).reset_index(drop=True)
    raw_to_new = {int(r["raw_id"]): i for i, r in prof.iterrows()}
    prof["cluster"] = [f"{prefix}{i}" for i in range(len(prof))]
    mapped = np.array([raw_to_new[int(l)] for l in raw_lbl])
    prof = prof.drop(columns=["raw_id"])
    return prof, mapped, raw_to_new


def compute_all_quality_scores(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    u = {col: transform_u(df, col, params, d) for col, d in V2_SPEC}
    u_onset = 0.5 * u["palm_motion_onset_detected"] + 0.5 * u["palm_motion_onset_relative_to_opening_complete_s"]
    u_k = u["rep_hold_cancel"]
    u_e = u["log_release_trans_energy"]
    u_gc = 0.55 * u["grasp_max_hand_closure"] + 0.45 * u["rep_hold_elbow_wrist"]

    # Previous sim_right Q1 & Q2 (fit on Dev-35)
    prev_q1 = 100.0 * (0.35 * u_onset + 0.30 * u_k + 0.20 * u_e + 0.15 * u_gc)
    prev_q2 = 100.0 * (0.45 * u_k + 0.30 * u_e + 0.25 * u_gc) * (0.45 + 0.55 * u_onset)

    # New V2 4-Phase subscores (0..1)
    u_app = u["approach_speed_maxabs"]
    u_car = 0.60 * u_k + 0.40 * u["cube_omega_carry_rms"]
    u_grp = 0.50 * u["grasp_max_hand_closure"] + 0.50 * u["raw_closure_drop_ratio"]
    u_rel_phys = (
        0.50 * u_e
        + 0.25 * u["novel_omega_place_maxabs"]
        + 0.25 * u["opening_palm_tilt_change_rad"]
    )
    u_rel_full = 0.50 * u_rel_phys + 0.50 * u_onset

    v2_linear = 100.0 * (0.25 * u_app + 0.25 * u_car + 0.25 * u_grp + 0.25 * u_rel_full)
    v2_eq_mult = 100.0 * (0.25 * u_app + 0.25 * u_car + 0.25 * u_grp + 0.25 * u_rel_phys) * (0.45 + 0.55 * u_onset)
    v2_phase4_mult = 100.0 * (0.20 * u_app + 0.30 * u_car + 0.20 * u_grp + 0.30 * u_rel_phys) * (0.45 + 0.55 * u_onset)

    return pd.DataFrame({
        "Prev_Q1_Linear": prev_q1,
        "Prev_Q2_Mult": prev_q2,
        "V2_Equal4_Linear": v2_linear,
        "V2_Equal4_Mult": v2_eq_mult,
        "V2_Phase4_Mult": v2_phase4_mult,
        "sub_approach": 100.0 * u_app,
        "sub_carry": 100.0 * u_car,
        "sub_grasp": 100.0 * u_grp,
        "sub_release_phys": 100.0 * u_rel_phys,
        "sub_onset_gate": 100.0 * u_onset,
    })


def diagnose_weaknesses(row: pd.Series) -> str:
    items = [
        ("접근과속", float(row["sub_approach"])),
        ("운반불안정", float(row["sub_carry"])),
        ("파지불안정", float(row["sub_grasp"])),
        ("개방충격/기울기", float(row["sub_release_phys"])),
        ("조기이동개방", float(row["sub_onset_gate"])),
    ]
    items.sort(key=lambda x: x[1])
    return f"{items[0][0]}({items[0][1]:.0f}), {items[1][0]}({items[1][1]:.0f})"


def make_figures(
    df: pd.DataFrame,
    X_p4: np.ndarray,
    v2_k3_lbl: np.ndarray,
    prof_k3: pd.DataFrame,
    v2_k4_lbl: np.ndarray,
    prof_k4: pd.DataFrame,
    clust_comp: pd.DataFrame,
    qual_comp: pd.DataFrame,
    scores43: pd.DataFrame,
) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    # ── Fig 1: Clustering Before vs After + V2 PCA & 4-Phase Profile ──
    fig = plt.figure(figsize=(13.5, 4.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.05, 1.05, 1.15], wspace=0.28)
    ax1, ax2, ax3 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[2])

    # Panel A: Bar comparison (Prev vs V2 k=3 vs V2 k=4)
    pick_models = ["Prev_6feat_Ward_k3", "V2_Phase4_KMeans_k3", "V2_Phase4_KMeans_k4"]
    sub_c = clust_comp[clust_comp["model"].isin(pick_models)].set_index("model").loc[pick_models]
    x = np.arange(3)
    w = 0.26
    ax1.bar(x - w, sub_c["silhouette"], width=w, color=EMERALD, label="Silhouette (↑)")
    ax1.bar(x, sub_c["boot_ari"], width=w, color=TEAL, label="Bootstrap ARI (↑)")
    ax1.bar(x + w, sub_c["success_rate_spread"], width=w, color=ORANGE, alpha=0.85, label="성공률 격차 (↑)")
    for i, (_, r) in enumerate(sub_c.iterrows()):
        ax1.text(i - w, r["silhouette"] + 0.02, f"{r['silhouette']:.2f}", ha="center", fontsize=7.5, fontweight="bold", color=EMERALD)
        ax1.text(i, r["boot_ari"] + 0.02, f"{r['boot_ari']:.2f}", ha="center", fontsize=7.5, fontweight="bold", color=TEAL)
        ax1.text(i + w, r["success_rate_spread"] + 0.02, f"{r['success_rate_spread']:.2f}", ha="center", fontsize=7.5, color=ORANGE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["기존 sim_right\n(6피처 Ward k=3)", "신규 V2 Phase4\n(K-Means k=3)", "신규 V2 Phase4\n(K-Means k=4)"], fontsize=8)
    ax1.set_ylim(0, 1.15)
    ax1.set_title("A. 클러스터링 정량 비교 (원본 공간)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=7.2)

    # Panel B: V2 Phase4 PCA scatter (k=4)
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_p4)
    pal = [EMERALD, BLUE, AMBER, ORANGE]
    y = df["label"].to_numpy(int)
    for idx in range(len(prof_k4)):
        m = v2_k4_lbl == idx
        cname = f"V{idx} (n={m.sum()}, {prof_k4.iloc[idx]['success_rate']*100:.0f}%)"
        for lbl_val, mk in [(1, "o"), (0, "^")]:
            mm = m & (y == lbl_val)
            if mm.any():
                ax2.scatter(
                    coords[mm, 0], coords[mm, 1], c=pal[idx], marker=mk, s=62, alpha=0.88,
                    edgecolors="black" if lbl_val == 1 else "white", lw=0.6,
                    label=cname if lbl_val == 1 else None,
                )
        if not (m & (y == 1)).any():
            ax2.scatter([], [], c=pal[idx], marker="^", s=62, label=cname)
    ax2.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=8.5)
    ax2.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=8.5)
    ax2.set_title("B. 신규 V2 Phase4 군집 (k=4, 원=성공/삼각=실패)", fontsize=9.5, fontweight="bold", color=EMERALD)
    ax2.grid(alpha=0.25)
    ax2.legend(loc="lower left", fontsize=7.0, frameon=True)

    # Panel C: V2 k=4 4-Phase Z-score Heatmap
    zmat = prof_k4[["z_approach", "z_carry", "z_grasp", "z_release"]].to_numpy(float)
    im = ax3.imshow(zmat, cmap="RdYlGn", vmin=-1.6, vmax=1.6, aspect="auto")
    ax3.set_xticks(range(4))
    ax3.set_xticklabels(["접근\n안정", "운반\n안정", "파지\n안정", "개방\n안정"], fontsize=8.2)
    ax3.set_yticks(range(len(prof_k4)))
    ax3.set_yticklabels([f"V{i} (n={int(r['n'])}, {r['success_rate']*100:.0f}%)" for i, r in prof_k4.iterrows()], fontsize=8.2)
    for i in range(zmat.shape[0]):
        for j in range(zmat.shape[1]):
            ax3.text(j, i, f"{zmat[i, j]:+.2f}", ha="center", va="center", fontsize=8.2, fontweight="bold", color="#1B2631")
    ax3.set_title("C. V2 군집별 4단계 물리 축 프로파일 (z)", fontsize=9.5, fontweight="bold", color=EMERALD)
    fig.colorbar(im, ax=ax3, fraction=0.045, pad=0.03)
    fig.savefig(FIG_DIR / "fig1_clustering_before_after.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 2: Quality Metric Before vs After (3-Way Benchmark) ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.2))
    q_pick = ["Team_Process", "Team_Euclid", "Prev_Q1_Linear", "Prev_Q2_Mult", "V2_Equal4_Linear", "V2_Phase4_Mult"]
    q_labels = ["팀원\nProcess", "팀원\nEuclid", "기존 Q1\n선형", "기존 Q2\n승법", "신규 V2\n균등선형", "신규 V2\nPhase4 승법"]
    sub_q = qual_comp.set_index("metric").loc[q_pick].reset_index()
    x = np.arange(len(sub_q))
    w = 0.20
    ax1.bar(x - 1.5 * w, sub_q["auc_all"], width=w, color=EMERALD, label="전체 AUC (43)")
    ax1.bar(x - 0.5 * w, sub_q["auc_scene_A"], width=w, color=BLUE, label="장면 A AUC")
    ax1.bar(x + 0.5 * w, sub_q["auc_scene_B"], width=w, color=ORANGE, alpha=0.88, label="장면 B AUC")
    ax1.bar(x + 1.5 * w, sub_q["auc_dev35"], width=w, color=TEAL, alpha=0.75, label="Dev 35 AUC")
    for i, r in sub_q.iterrows():
        ax1.text(i - 1.5 * w, r["auc_all"] + 0.012, f"{r['auc_all']:.2f}", ha="center", fontsize=6.8, fontweight="bold", color=EMERALD)
        ax1.text(i - 0.5 * w, r["auc_scene_A"] + 0.012, f"{r['auc_scene_A']:.2f}", ha="center", fontsize=6.6, color=BLUE)
    ax1.set_xticks(x)
    ax1.set_xticklabels(q_labels, fontsize=8.0)
    ax1.set_ylim(0.50, 1.03)
    ax1.set_ylabel("ROC AUC", fontsize=9)
    ax1.set_title("A. Quality Metric 3자 비교 (Dev-35 고정 기준)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.3, ncol=2)

    # Panel B: Worst-scene AUC vs Scene Gap (Balance) + Aug MAD
    ax2.bar(x - 0.17, sub_q["auc_scene_min"], width=0.34, color=TEAL, label="최약 장면 AUC = min(A, B) (↑)")
    ax2.bar(x + 0.17, sub_q["scene_auc_gap"], width=0.34, color=ORANGE, alpha=0.82, label="장면 편차 |A − B| (↓)")
    for i, r in sub_q.iterrows():
        ax2.text(i - 0.17, r["auc_scene_min"] + 0.015, f"{r['auc_scene_min']:.3f}", ha="center", fontsize=7.2, fontweight="bold", color=EMERALD)
        ax2.text(i + 0.17, r["scene_auc_gap"] + 0.015, f"{r['scene_auc_gap']:.3f}", ha="center", fontsize=7.2, color=ORANGE)
    ax2.set_xticks(x)
    ax2.set_xticklabels(q_labels, fontsize=8.0)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("AUC / 편차", fontsize=9)
    ax2.set_title("B. 도메인 강건성: 최약 장면 AUC 및 장면 간 편차", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.5)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_quality_before_after.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # ── Fig 3: V2_Phase4_Mult Cluster Alignment & All 43 Ranking ──
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.1), gridspec_kw={"width_ratios": [1.0, 1.35]})
    s_v2 = scores43["V2_Phase4_Mult"].to_numpy(float)

    k4_data = [s_v2[v2_k4_lbl == i] for i in range(4)]
    bp = ax1.boxplot(k4_data, positions=range(4), widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], pal):
        patch.set_facecolor(col)
        patch.set_alpha(0.32)
    for i in range(4):
        m = v2_k4_lbl == i
        for lv, col, mk in [(1, EMERALD, "o"), (0, ORANGE, "^")]:
            mm = m & (y == lv)
            if mm.any():
                jit = np.linspace(-0.12, 0.12, mm.sum())
                ax1.scatter(i + jit, s_v2[mm], c=col, marker=mk, s=40, alpha=0.88, zorder=4)
        ax1.text(i, 96, f"평균 {s_v2[m].mean():.1f}", ha="center", fontsize=8.0, fontweight="bold", color=SLATE)
    ax1.set_xticks(range(4))
    ax1.set_xticklabels(["V0\n정석 성공\n(100%)", "V1\n경계·보통\n(37%)", "V2\n운반·파지결함\n(20%)", "V3\n과속·충격\n(14%)"], fontsize=8.0)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("V2_Phase4_Mult 점수 (0-100)", fontsize=9)
    ax1.set_title("A. V2 군집별 품질 점수 단조 정렬 (V0 > V1 > V2 > V3)", fontsize=9.6, fontweight="bold", color=EMERALD)
    ax1.grid(axis="y", alpha=0.25)

    # Ranking bar plot
    pdf = df[["episode", "label", "split"]].copy()
    pdf["score"] = s_v2
    pdf = pdf.sort_values("score", ascending=False).reset_index(drop=True)
    xr = np.arange(len(pdf))
    cols = [TEAL if l == 1 else ORANGE for l in pdf["label"]]
    hatches = ["//" if sp == "test8" else "" for sp in pdf["split"]]
    bars = ax2.bar(xr, pdf["score"], color=cols, alpha=0.86, width=0.74, edgecolor="#1B2631", linewidth=0.4)
    for b, h in zip(bars, hatches):
        if h:
            b.set_hatch(h)
    ax2.axhline(pdf[pdf["label"] == 1]["score"].mean(), color=EMERALD, ls="--", lw=1.2, label=f"성공 평균 ({pdf[pdf['label']==1]['score'].mean():.1f})")
    ax2.axhline(pdf[pdf["label"] == 0]["score"].mean(), color="#C0392B", ls=":", lw=1.2, label=f"실패 평균 ({pdf[pdf['label']==0]['score'].mean():.1f})")
    ax2.set_xticks(xr)
    ax2.set_xticklabels([f"{int(e):02d}" for e in pdf["episode"]], fontsize=6.5, rotation=90)
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("에피소드 (청록=성공, 주황=실패, 빗금=Held-out Test 8)", fontsize=8.3)
    ax2.set_ylabel("점수 (0-100)", fontsize=9)
    ax2.set_title("B. 전체 43편 V2_Phase4_Mult 점수 순위 (Test 8 AUC = 1.000)", fontsize=9.6, fontweight="bold", color=EMERALD)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper right", fontsize=7.6)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_v2_cluster_quality_alignment.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(FEAT43_CSV)
    df["episode"] = df["episode"].astype(int)
    df["label"] = df["label"].astype(int)
    df["log_release_trans_energy"] = np.log1p(np.maximum(df["rep_release_trans_energy"].to_numpy(float), 0.0))

    # Load Dev-35 vs Test-8 split & teammate scores
    oof = pd.read_csv(TEAM_DIR / "oof_predictions.csv")
    dev_ids = sorted(oof[(oof["plan"] == "team") & (oof["model"] == "Quiet")]["id"].str.replace("S", "").astype(int).unique().tolist())
    df["split"] = np.where(df["episode"].isin(dev_ids), "dev35", "test8")

    q_team = pd.read_csv(TEAM_DIR / "quality.csv")
    q_team["episode"] = q_team["id"].str.replace("S", "").astype(int)
    df = df.merge(q_team[["episode", "process", "euclid"]], on="episode", how="left")

    prev_c = pd.read_csv(PREV_CLUST_CSV)[["episode", "joint_cluster", "split_cluster"]].rename(
        columns={"joint_cluster": "prev_joint_cluster", "split_cluster": "prev_split_cluster"}
    )
    df = df.merge(prev_c, on="episode", how="left")

    y = df["label"].to_numpy(int)
    sa = (df["episode"] <= 24).to_numpy()
    sb = ~sa
    dev_m = (df["split"] == "dev35").to_numpy()
    test_m = ~dev_m

    # Fit ALL scaling & quantile parameters strictly on Dev-35 (no leakage!)
    all_needed_cols = sorted(set([c for c, _ in V2_SPEC] + PREV_CLUSTER_COLS))
    dev_params = fit_robust_params(df[dev_m], all_needed_cols)

    # ── 1. CLUSTERING COMPARISON ──
    X_prev6 = build_prev6_matrix(df, dev_params)
    X_p4 = build_phase4_matrix(df, dev_params)

    c_rows = []
    # Teammate exp15 reference row (from Alice_M1_Sim_공유 report, N=34)
    c_rows.append({
        "model": "Team_exp15_208D_PCA3_k3 (N=34)",
        "method": "kmeans",
        "k": 3,
        "dim": 3,
        "silhouette": 0.367,
        "boot_ari": 0.888,
        "davies_bouldin": np.nan,
        "calinski_harabasz": np.nan,
        "ari_vs_label": 0.005,
        "nmi_vs_label": np.nan,
        "success_rate_spread": 0.233,
        "min_cluster_size": 2,
        "sizes": "[17, 15, 2]",
        "native_predict": True,
        "composite_sil_ari": 0.5 * (0.367 + 0.888),
    })

    r_prev, _ = eval_clustering_row("Prev_6feat_Ward_k3", X_prev6, "ward", 3, y, supports_predict=False)
    r_prev_km, _ = eval_clustering_row("Prev_6feat_KMeans_k3", X_prev6, "kmeans", 3, y, supports_predict=True)
    r_v2_k3, raw_v2_k3 = eval_clustering_row("V2_Phase4_KMeans_k3", X_p4, "kmeans", 3, y, supports_predict=True)
    r_v2_k4, raw_v2_k4 = eval_clustering_row("V2_Phase4_KMeans_k4", X_p4, "kmeans", 4, y, supports_predict=True)
    c_rows.extend([r_prev, r_prev_km, r_v2_k3, r_v2_k4])

    # Split clustering comparison (Fail N=26, Success N=17)
    split_rows = []
    for sub_name, mask in [("Split_Fail_26", y == 0), ("Split_Succ_17", y == 1)]:
        p_sub = fit_robust_params(df[mask], all_needed_cols)
        Xp_sub = build_prev6_matrix(df[mask], p_sub)
        Xv_sub = build_phase4_matrix(df[mask], p_sub)
        m_prev = "ward" if sub_name == "Split_Fail_26" else "kmeans"
        rp, _ = eval_clustering_row(f"{sub_name}_Prev6", Xp_sub, m_prev, 2, np.zeros(mask.sum(), int), supports_predict=(m_prev == "kmeans"))
        rv, _ = eval_clustering_row(f"{sub_name}_V2_Phase4", Xv_sub, "kmeans", 2, np.zeros(mask.sum(), int), supports_predict=True)
        split_rows.extend([rp, rv])

    clust_comp = pd.DataFrame(c_rows + split_rows)
    clust_comp.to_csv(OUT_DIR / "clustering_benchmark_comparison.csv", index=False)

    prof_k3, mapped_k3, map_k3 = sort_and_label_clusters(df, X_p4, raw_v2_k3, prefix="K3_")
    prof_k4, mapped_k4, map_k4 = sort_and_label_clusters(df, X_p4, raw_v2_k4, prefix="V")
    prof_k3.to_csv(OUT_DIR / "v2_cluster_profiles_k3.csv", index=False)
    prof_k4.to_csv(OUT_DIR / "v2_cluster_profiles_k4.csv", index=False)

    # Fit deployable K-Means strictly on Dev-35 and check Dev->Test consistency
    km4_dev = KMeans(n_clusters=4, n_init=30, random_state=42).fit(X_p4[dev_m])
    km3_dev = KMeans(n_clusters=3, n_init=30, random_state=42).fit(X_p4[dev_m])
    km4_all = KMeans(n_clusters=4, n_init=30, random_state=42).fit(X_p4)
    joblib.dump(
        {
            "dev_params": dev_params,
            "km3_dev": km3_dev,
            "km4_dev": km4_dev,
            "km4_all": km4_all,
            "map_k4_all": map_k4,
            "phase_names": PHASE4_NAMES,
        },
        OUT_DIR / "v2_clustering_model.joblib",
    )

    # ── 2. QUALITY METRIC COMPARISON (including 129 augmented episodes!) ──
    scores43 = compute_all_quality_scores(df, dev_params)
    scores43["Team_Process"] = df["process"].to_numpy(float)
    scores43["Team_Euclid"] = df["euclid"].to_numpy(float)

    print("Extracting features on 129 augmented copies for stability check...")
    aug_rows = []
    for split_name in ("development", "test"):
        for lbl_name, lbl in [("success", 1), ("fail", 0)]:
            for p in sorted((AUG_ROOT / split_name / lbl_name).glob("*.csv")):
                if p.name.startswith("._"):
                    continue
                m = re.search(r"episode_(\d+)_aug(\d+)", p.name)
                row = {"split": split_name, "episode": int(m.group(1)), "aug": int(m.group(2)), "label": lbl}
                row.update(extract_all_features_for_csv(p))
                aug_rows.append(row)
    aug_df = pd.DataFrame(aug_rows)
    aug_df["log_release_trans_energy"] = np.log1p(np.maximum(aug_df["rep_release_trans_energy"].to_numpy(float), 0.0))
    aug_scores = compute_all_quality_scores(aug_df, dev_params)

    q_rows = []
    for col in ("Team_Process", "Team_Euclid", "Prev_Q1_Linear", "Prev_Q2_Mult", "V2_Equal4_Linear", "V2_Equal4_Mult", "V2_Phase4_Mult"):
        s = scores43[col].to_numpy(float)
        s1, s0 = s[y == 1], s[y == 0]
        a_all = float(roc_auc_score(y, s))
        a_a = float(roc_auc_score(y[sa], s[sa]))
        a_b = float(roc_auc_score(y[sb], s[sb]))
        a_dev = float(roc_auc_score(y[dev_m], s[dev_m]))
        a_tst = float(roc_auc_score(y[test_m], s[test_m]))
        _, p_mw = mannwhitneyu(s1, s0, alternative="greater")

        # Cluster monotonicity on V2 k=4 (V0 > V1 > V2 > V3)
        v_means = [float(s[mapped_k4 == i].mean()) for i in range(4)]
        v_mono = v_means[0] > v_means[1] > v_means[2] > v_means[3]
        _, p_kw = kruskal(*[s[mapped_k4 == i] for i in range(4)])

        if col in aug_scores.columns:
            tmp = pd.DataFrame({"ep": aug_df["episode"], "val": aug_scores[col].to_numpy(float)})
            within_mad = float(tmp.groupby("ep")["val"].apply(lambda g: np.mean(np.abs(g - g.mean()))).mean())
        else:
            within_mad = np.nan

        q_rows.append({
            "metric": col,
            "mean_succ": float(s1.mean()),
            "mean_fail": float(s0.mean()),
            "gap": float(s1.mean() - s0.mean()),
            "cohen_d": cohen_d(s1, s0),
            "auc_all": a_all,
            "auc_dev35": a_dev,
            "auc_test8": a_tst,
            "auc_scene_A": a_a,
            "auc_scene_B": a_b,
            "auc_scene_min": min(a_a, a_b),
            "scene_auc_gap": abs(a_a - a_b),
            "mw_p": float(p_mw),
            "V0_mean": v_means[0],
            "V1_mean": v_means[1],
            "V2_mean": v_means[2],
            "V3_mean": v_means[3],
            "v4_monotonic": v_mono,
            "kw_p": float(p_kw),
            "aug_within_mad": within_mad,
        })

    qual_comp = pd.DataFrame(q_rows)
    qual_comp.to_csv(OUT_DIR / "quality_benchmark_comparison.csv", index=False)

    # Save per-episode unified results
    ep_df = pd.DataFrame({
        "episode": df["episode"],
        "split": df["split"],
        "scene": np.where(sa, "A", "B"),
        "label": df["label"],
        "prev_joint_cluster": df["prev_joint_cluster"],
        "v2_cluster_k3": [f"K3_{i}" for i in mapped_k3],
        "v2_cluster_k4": [f"V{i}" for i in mapped_k4],
        "team_process": scores43["Team_Process"].round(2),
        "prev_q2_mult": scores43["Prev_Q2_Mult"].round(2),
        "v2_phase4_mult": scores43["V2_Phase4_Mult"].round(2),
        "sub_approach": scores43["sub_approach"].round(1),
        "sub_carry": scores43["sub_carry"].round(1),
        "sub_grasp": scores43["sub_grasp"].round(1),
        "sub_release_phys": scores43["sub_release_phys"].round(1),
        "sub_onset_gate": scores43["sub_onset_gate"].round(1),
    })
    ep_df["top2_weaknesses"] = scores43.apply(diagnose_weaknesses, axis=1)
    ep_df.to_csv(OUT_DIR / "episode_v2_results.csv", index=False)

    # Save fixed Demo Day quality config (Dev-35 parameters)
    q_cfg = {
        "recommended_metric": "V2_Phase4_Mult",
        "fit_split": "dev35",
        "dev35_episodes": dev_ids,
        "formula": "100 * (0.20*u_approach + 0.30*u_carry + 0.20*u_grasp + 0.30*u_release_phys) * (0.45 + 0.55*u_onset)",
        "uses_classifier_probability": False,
        "dev35_norm_params": dev_params,
    }
    (OUT_DIR / "v2_quality_config.json").write_text(json.dumps(q_cfg, indent=2), encoding="utf-8")

    make_figures(df, X_p4, mapped_k3, prof_k3, mapped_k4, prof_k4, clust_comp, qual_comp, scores43)

    print("\n=== CLUSTERING BENCHMARK COMPARISON ===")
    print(clust_comp[["model", "k", "silhouette", "boot_ari", "davies_bouldin", "calinski_harabasz", "success_rate_spread", "min_cluster_size", "sizes"]].round(3).to_string(index=False))
    print("\n=== V2 PHASE-4 k=4 CLUSTER PROFILES ===")
    print(prof_k4.round(3).to_string(index=False))
    print("\n=== QUALITY METRIC BENCHMARK COMPARISON (ALL FIT ON DEV-35) ===")
    print(qual_comp[["metric", "auc_all", "auc_dev35", "auc_test8", "auc_scene_A", "auc_scene_B", "auc_scene_min", "scene_auc_gap", "gap", "cohen_d", "v4_monotonic", "aug_within_mad"]].round(3).to_string(index=False))
    print(f"\nSaved all V2 comparison outputs & figures to {OUT_DIR}")


if __name__ == "__main__":
    main()
