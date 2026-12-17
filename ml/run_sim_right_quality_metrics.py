#!/usr/bin/env python3
"""Design, compare, and validate 5 Motion Quality Metric formulations (0-100) on 2nd Sim Data.

Evaluates Q1..Q5 across:
  1. Success vs Fail separation (gap, Cohen's d, ROC AUC, Mann-Whitney p)
  2. Scene A (EP<=24) vs Scene B (EP>=25) consistency (AUC & gap)
  3. Monotonic alignment with Problem 3 Clusters (J0 > J1 > J2 and S0/S1 > F1 > F0)
  4. Within-episode stability across 129 augmented copies (`data2 전체 증강본`)
  5. Score distribution health (mean, std, range)

Outputs saved to ``ml/outputs/sim_right/quality/``.
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from evaluate_sim_right_improvements import AUG_ROOT, extract_all_features_for_csv  # noqa: E402

CLUST_CSV = ROOT / "ml" / "outputs" / "sim_right" / "clustering" / "episode_cluster_assignments.csv"
FEAT43_CSV = ROOT / "ml" / "outputs" / "sim_right" / "improvements" / "all_43_features_merged.csv"
OUT_DIR = ROOT / "ml" / "outputs" / "sim_right" / "quality"
FIG_DIR = OUT_DIR / "figures"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

EMERALD = "#0E6251"
TEAL = "#148F77"
ORANGE = "#D35400"
SLATE = "#2C3E50"
PURPLE = "#7D3C98"

# Pure physical features selected from Problem 2 & Problem 3 (no tilt penalty, no classifier P_success)
PHYS_SPEC = [
    ("palm_motion_onset_detected", "invert"),
    ("palm_motion_onset_relative_to_opening_complete_s", "as_is"),
    ("rep_hold_cancel", "as_is"),
    ("log_release_trans_energy", "invert"),
    ("grasp_max_hand_closure", "invert"),
    ("rep_hold_elbow_wrist", "as_is"),
]


def cohen_d(x1: np.ndarray, x0: np.ndarray) -> float:
    n1, n0 = len(x1), len(x0)
    sp = np.sqrt(((n1 - 1) * np.var(x1, ddof=1) + (n0 - 1) * np.var(x0, ddof=1)) / (n1 + n0 - 2))
    return float((np.mean(x1) - np.mean(x0)) / sp) if sp > 1e-12 else 0.0


def fit_norm_params(df_ref: pd.DataFrame) -> dict:
    """Fit fixed normalization parameters strictly on original 43 episodes (no test refitting)."""
    params = {}
    y = df_ref["label"].to_numpy(int)
    for col, direction in PHYS_SPEC:
        arr = df_ref[col].to_numpy(float)
        q05, q50, q95 = np.percentile(arr, [5, 50, 95])
        q25, q75 = np.percentile(arr, [25, 75])
        iqr = float(q75 - q25)
        scale = iqr / 1.349 if iqr > 1e-6 else max(float(np.std(arr)), 1e-6)
        d_val = abs(cohen_d(arr[y == 1], arr[y == 0]))
        params[col] = {
            "direction": direction,
            "q05": float(q05),
            "q50": float(q50),
            "q95": float(q95),
            "scale": float(scale),
            "abs_d": float(d_val),
        }
    # Clean-success reference distribution (for Q4 Mahalanobis)
    succ = df_ref[df_ref["label"] == 1]
    clean_cols = [c for c, _ in PHYS_SPEC]
    mu_clean = succ[clean_cols].mean().to_numpy(float)
    std_clean = np.maximum(df_ref[clean_cols].std().to_numpy(float), 1e-4)
    params["_clean_ref"] = {"cols": clean_cols, "mu": mu_clean.tolist(), "std": std_clean.tolist()}
    return params


def compute_subscores(df: pd.DataFrame, params: dict) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    u: dict[str, np.ndarray] = {}
    z: dict[str, np.ndarray] = {}
    for col, direction in PHYS_SPEC:
        p = params[col]
        arr = df[col].to_numpy(float)
        if col == "palm_motion_onset_detected":
            ui = 1.0 - np.clip(arr, 0.0, 1.0)
            zi = np.where(arr < 0.5, 1.0, -1.5)
        else:
            span = max(p["q95"] - p["q05"], 1e-6)
            raw_u = np.clip((arr - p["q05"]) / span, 0.0, 1.0)
            ui = raw_u if direction == "as_is" else (1.0 - raw_u)
            raw_z = np.clip((arr - p["q50"]) / p["scale"], -3.0, 3.0)
            zi = raw_z if direction == "as_is" else -raw_z
        u[col] = ui
        z[col] = zi
    return u, z


def score_all_metrics(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    u, z = compute_subscores(df, params)

    u_onset = 0.5 * u["palm_motion_onset_detected"] + 0.5 * u["palm_motion_onset_relative_to_opening_complete_s"]
    u_k = u["rep_hold_cancel"]
    u_e = u["log_release_trans_energy"]
    u_gc = 0.55 * u["grasp_max_hand_closure"] + 0.45 * u["rep_hold_elbow_wrist"]

    z_onset = 0.5 * z["palm_motion_onset_detected"] + 0.5 * z["palm_motion_onset_relative_to_opening_complete_s"]
    z_k = z["rep_hold_cancel"]
    z_e = z["log_release_trans_energy"]
    z_gc = 0.55 * z["grasp_max_hand_closure"] + 0.45 * z["rep_hold_elbow_wrist"]

    # Q1: Linear 4-axis domain weighted sum
    q1 = 100.0 * (0.35 * u_onset + 0.30 * u_k + 0.20 * u_e + 0.15 * u_gc)

    # Q2: Multiplicative / Weakest-link penalty (early palm motion penalizes whole score)
    base_motion = 0.45 * u_k + 0.30 * u_e + 0.25 * u_gc
    q2 = 100.0 * base_motion * (0.45 + 0.55 * u_onset)

    # Q3: Robust Z-score Sigmoid (smooth, no hard clipping saturation on extreme test inputs)
    z_comb = 0.35 * z_onset + 0.30 * z_k + 0.20 * z_e + 0.15 * z_gc
    q3 = 100.0 / (1.0 + np.exp(-1.5 * z_comb))

    # Q4: Clean-Success Reference Distance (Diagonal Mahalanobis exponential decay)
    ref = params["_clean_ref"]
    X = df[ref["cols"]].to_numpy(float)
    mu = np.array(ref["mu"])
    sd = np.array(ref["std"])
    # One-sided penalty: only penalize deviations in the "worse" direction for directional features
    diff = (X - mu) / sd
    dirs = np.array([1.0 if d == "as_is" else -1.0 for _, d in PHYS_SPEC])
    worse = np.maximum(-diff * dirs[None, :], 0.0)
    dist2 = np.mean(worse**2, axis=1)
    q4 = 100.0 * np.exp(-0.9 * dist2)

    # Q5: Pure-physics |Cohen's d| weighted sum (no P_success)
    d_weights = np.array([params[c]["abs_d"] for c, _ in PHYS_SPEC], dtype=float)
    d_weights = d_weights / np.sum(d_weights)
    q5 = 100.0 * sum(w * u[c] for w, (c, _) in zip(d_weights, PHYS_SPEC))

    out = pd.DataFrame({
        "Q1_linear_4axis": q1,
        "Q2_mult_penalty": q2,
        "Q3_robust_sigmoid": q3,
        "Q4_clean_distance": q4,
        "Q5_cohend_weighted": q5,
        "sub_onset": 100.0 * u_onset,
        "sub_cancel_K": 100.0 * u_k,
        "sub_energy_E": 100.0 * u_e,
        "sub_grip_coord": 100.0 * u_gc,
    })
    return out


def evaluate_metrics(df43: pd.DataFrame, scores43: pd.DataFrame, aug_df: pd.DataFrame, aug_scores: pd.DataFrame) -> pd.DataFrame:
    y = df43["label"].to_numpy(int)
    scene_a = (df43["episode"] <= 24).to_numpy()
    scene_b = ~scene_a
    jc = df43["joint_cluster"].to_numpy()
    sc = df43["split_cluster"].to_numpy()

    rows = []
    for col in ("Q1_linear_4axis", "Q2_mult_penalty", "Q3_robust_sigmoid", "Q4_clean_distance", "Q5_cohend_weighted"):
        s = scores43[col].to_numpy(float)
        s1, s0 = s[y == 1], s[y == 0]
        auc_all = float(roc_auc_score(y, s))
        auc_a = float(roc_auc_score(y[scene_a], s[scene_a]))
        auc_b = float(roc_auc_score(y[scene_b], s[scene_b]))
        d_val = cohen_d(s1, s0)
        _, p_mw = mannwhitneyu(s1, s0, alternative="greater")

        # Cluster monotonicity
        j_means = {k: float(s[jc == k].mean()) for k in ("J0", "J1", "J2")}
        s_means = {k: float(s[sc == k].mean()) for k in ("S0", "S1", "F1", "F0")}
        j_mono = j_means["J0"] > j_means["J1"] > j_means["J2"]
        s_mono = (min(s_means["S0"], s_means["S1"]) > s_means["F1"]) and (s_means["F1"] > s_means["F0"])
        _, p_kw = kruskal(s[jc == "J0"], s[jc == "J1"], s[jc == "J2"])

        # Augmented stability (mean within-episode MAD across 3 copies)
        tmp = pd.DataFrame({"ep": aug_df["episode"], "val": aug_scores[col].to_numpy(float)})
        within_mad = float(tmp.groupby("ep")["val"].apply(lambda g: np.mean(np.abs(g - g.mean()))).mean())

        rows.append({
            "metric": col,
            "mean_succ": float(s1.mean()),
            "mean_fail": float(s0.mean()),
            "gap": float(s1.mean() - s0.mean()),
            "cohen_d": d_val,
            "auc_all": auc_all,
            "auc_scene_A": auc_a,
            "auc_scene_B": auc_b,
            "auc_scene_min": min(auc_a, auc_b),
            "mw_p": float(p_mw),
            "J0_mean": j_means["J0"],
            "J1_mean": j_means["J1"],
            "J2_mean": j_means["J2"],
            "S0_mean": s_means["S0"],
            "S1_mean": s_means["S1"],
            "F1_mean": s_means["F1"],
            "F0_mean": s_means["F0"],
            "j_monotonic": j_mono,
            "s_monotonic": s_mono,
            "kw_p": float(p_kw),
            "aug_within_mad": within_mad,
            "score_std": float(s.std()),
            "score_min": float(s.min()),
            "score_max": float(s.max()),
        })
    return pd.DataFrame(rows).sort_values("auc_all", ascending=False).reset_index(drop=True)


def make_figures(df43: pd.DataFrame, scores43: pd.DataFrame, comp: pd.DataFrame, winner: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    m_labels = {
        "Q1_linear_4axis": "Q1\n선형 4축",
        "Q2_mult_penalty": "Q2\n승법 페널티",
        "Q3_robust_sigmoid": "Q3\n시그모이드",
        "Q4_clean_distance": "Q4\n정석성공 거리",
        "Q5_cohend_weighted": "Q5\n|d| 비례가중",
    }

    # Fig 1: Comparison of Q1..Q5 (AUC all / Scene A / Scene B + Cohen's d & Aug MAD)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))
    c_ord = comp.sort_values("metric").reset_index(drop=True)
    x = np.arange(len(c_ord))
    w = 0.25
    ax1.bar(x - w, c_ord["auc_all"], width=w, color=EMERALD, label="전체 ROC AUC")
    ax1.bar(x, c_ord["auc_scene_A"], width=w, color=TEAL, label="장면 A AUC")
    ax1.bar(x + w, c_ord["auc_scene_B"], width=w, color=ORANGE, alpha=0.88, label="장면 B AUC")
    for i, v in enumerate(c_ord["auc_all"]):
        ax1.text(i - w, v + 0.015, f"{v:.3f}", ha="center", fontsize=7.5, fontweight="bold", color=EMERALD)
    ax1.set_xticks(x)
    ax1.set_xticklabels([m_labels[m] for m in c_ord["metric"]], fontsize=8.2)
    ax1.set_ylim(0.55, 1.02)
    ax1.set_ylabel("ROC AUC", fontsize=9)
    ax1.set_title("5가지 Quality Metric 성패 변별력 (전체 · 장면 A · 장면 B)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax1.grid(axis="y", alpha=0.25)
    ax1.legend(loc="lower right", fontsize=7.5)

    ax2.bar(x - 0.16, c_ord["gap"], width=0.32, color=TEAL, label="성공−실패 점수 차 (점)")
    ax2_t = ax2.twinx()
    ax2_t.plot(x + 0.16, c_ord["aug_within_mad"], marker="D", color=ORANGE, lw=2.0, ms=6, label="증강 3사본 평균편차 MAD (점)")
    for i, (g, m) in enumerate(zip(c_ord["gap"], c_ord["aug_within_mad"])):
        ax2.text(i - 0.16, g + 0.8, f"+{g:.1f}", ha="center", fontsize=7.8, fontweight="bold", color=EMERALD)
        ax2_t.text(i + 0.16, m + 0.12, f"{m:.2f}", ha="center", fontsize=7.8, color=ORANGE)
    ax2.set_xticks(x)
    ax2.set_xticklabels([m_labels[m] for m in c_ord["metric"]], fontsize=8.2)
    ax2.set_ylim(0, 55)
    ax2_t.set_ylim(0, 4.0)
    ax2.set_ylabel("성공-실패 평균 점수 차 (점)", fontsize=9, color=EMERALD)
    ax2_t.set_ylabel("증강 사본 간 평균편차 MAD (점)", fontsize=9, color=ORANGE)
    ax2.set_title("점수 분리폭(Gap) vs 증강본 안정성(MAD)", fontsize=9.8, fontweight="bold", color=EMERALD)
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig1_metric_comparison.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 2: Winner score distribution by Joint Cluster (J0/J1/J2) & Split Cluster (S0/S1/F1/F0)
    s_win = scores43[winner].to_numpy(float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.0))

    j_order = ["J0", "J1", "J2"]
    j_names = ["J0\n정상·안정\n(n=27)", "J1\n운반불안정\n(n=10)", "J2\n조기이동·고충격\n(n=6)"]
    j_data = [s_win[df43["joint_cluster"] == k] for k in j_order]
    bp1 = ax1.boxplot(j_data, positions=[0, 1, 2], widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp1["boxes"], [TEAL, "#F39C12", ORANGE]):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    for idx, k in enumerate(j_order):
        m = df43["joint_cluster"] == k
        for lbl, col, mk in [(1, EMERALD, "o"), (0, ORANGE, "^")]:
            mm = m & (df43["label"] == lbl)
            if mm.any():
                jitter = np.linspace(-0.12, 0.12, mm.sum())
                ax1.scatter(idx + jitter, s_win[mm], c=col, marker=mk, s=42, alpha=0.85, zorder=4)
        ax1.text(idx, 97, f"평균 {s_win[m].mean():.1f}", ha="center", fontsize=8.3, fontweight="bold", color=SLATE)
    ax1.set_xticks([0, 1, 2])
    ax1.set_xticklabels(j_names, fontsize=8.3)
    ax1.set_ylim(0, 105)
    ax1.set_ylabel(f"{m_labels[winner]} 점수 (0-100)", fontsize=9)
    ax1.set_title("통합 군집별 품질 점수 분포 (J0 > J1 > J2)", fontsize=10, fontweight="bold", color=EMERALD)
    ax1.grid(axis="y", alpha=0.25)

    s_order = ["S0", "S1", "F1", "F0"]
    s_names = ["S0\n정석 성공\n(n=10)", "S1\n보정 성공\n(n=7)", "F1\n미세·경계 실패\n(n=16)", "F0\n명확 결함 실패\n(n=10)"]
    s_data = [s_win[df43["split_cluster"] == k] for k in s_order]
    bp2 = ax2.boxplot(s_data, positions=[0, 1, 2, 3], widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp2["boxes"], [EMERALD, TEAL, "#F39C12", ORANGE]):
        patch.set_facecolor(col)
        patch.set_alpha(0.35)
    for idx, k in enumerate(s_order):
        m = df43["split_cluster"] == k
        col = EMERALD if k.startswith("S") else ORANGE
        mk = "o" if k.startswith("S") else "^"
        jitter = np.linspace(-0.12, 0.12, m.sum())
        ax2.scatter(idx + jitter, s_win[m], c=col, marker=mk, s=42, alpha=0.85, zorder=4)
        ax2.text(idx, 97, f"평균 {s_win[m].mean():.1f}", ha="center", fontsize=8.3, fontweight="bold", color=SLATE)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xticklabels(s_names, fontsize=8.2)
    ax2.set_ylim(0, 105)
    ax2.set_ylabel(f"{m_labels[winner]} 점수 (0-100)", fontsize=9)
    ax2.set_title("분리 군집별 품질 점수 분포 (S0/S1 > F1 > F0)", fontsize=10, fontweight="bold", color=EMERALD)
    ax2.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig2_cluster_score_alignment.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Fig 3: All 43 episodes ranked by winner score (with subscore breakdown or Scene A/B)
    fig, ax = plt.subplots(figsize=(11.2, 3.8))
    plot_df = df43[["episode", "label", "joint_cluster", "split_cluster"]].copy()
    plot_df["score"] = s_win
    plot_df = plot_df.sort_values("score", ascending=False).reset_index(drop=True)
    x = np.arange(len(plot_df))
    cols = [TEAL if l == 1 else ORANGE for l in plot_df["label"]]
    ax.bar(x, plot_df["score"], color=cols, alpha=0.86, width=0.72)
    ax.axhline(plot_df[plot_df["label"] == 1]["score"].mean(), color=EMERALD, ls="--", lw=1.2, label=f"성공 평균 ({plot_df[plot_df['label']==1]['score'].mean():.1f}점)")
    ax.axhline(plot_df[plot_df["label"] == 0]["score"].mean(), color="#C0392B", ls=":", lw=1.2, label=f"실패 평균 ({plot_df[plot_df['label']==0]['score'].mean():.1f}점)")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{e:02d}" for e in plot_df["episode"]], fontsize=6.8)
    ax.set_ylim(0, 105)
    ax.set_xlabel("원본 에피소드 번호 (점수 내림차순 정렬 · 청록=성공, 주황=실패)", fontsize=8.5)
    ax.set_ylabel(f"{m_labels[winner]} 점수 (0-100)", fontsize=9)
    ax.set_title(f"원본 43편 전체 {m_labels[winner]} 품질 점수 순위", fontsize=10.5, fontweight="bold", color=EMERALD)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    fig.savefig(FIG_DIR / "fig3_episode_score_ranking.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df_c = pd.read_csv(CLUST_CSV)
    df_c["episode"] = df_c["episode"].astype(int)
    df_c["label"] = df_c["label"].astype(int)

    params = fit_norm_params(df_c)
    scores43 = score_all_metrics(df_c, params)

    # Extract features on 129 augmented copies to measure within-episode score stability
    print("Extracting features on 129 augmented episodes for score stability check...")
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
    aug_scores = score_all_metrics(aug_df, params)

    comp = evaluate_metrics(df_c, scores43, aug_df, aug_scores)
    comp.to_csv(OUT_DIR / "quality_metric_comparison.csv", index=False)

    # Choose best metric (highest AUC + monotonic on both J and S + low MAD)
    winner = str(comp.iloc[0]["metric"])
    make_figures(df_c, scores43, comp, winner)

    # Save per-episode scores + Demo Day quality_config.json
    ep_out = pd.concat([df_c[["episode", "label", "joint_cluster", "split_cluster"]], scores43.round(2)], axis=1)
    ep_out.to_csv(OUT_DIR / "episode_quality_scores.csv", index=False)

    config_out = {
        "recommended_metric": winner,
        "scale": [0, 100],
        "uses_classifier_probability": False,
        "normalization_params": params,
        "comparison_summary": comp.to_dict(orient="records"),
    }
    (OUT_DIR / "quality_config.json").write_text(json.dumps(config_out, indent=2), encoding="utf-8")

    print("\n=== QUALITY METRIC COMPARISON (Q1..Q5) ===")
    cols_show = ["metric", "mean_succ", "mean_fail", "gap", "cohen_d", "auc_all", "auc_scene_A", "auc_scene_B", "J0_mean", "J1_mean", "J2_mean", "aug_within_mad"]
    print(comp[cols_show].round(3).to_string(index=False))
    print("\nSplit cluster means (S0, S1, F1, F0) & monotonicity:")
    print(comp[["metric", "S0_mean", "S1_mean", "F1_mean", "F0_mean", "j_monotonic", "s_monotonic", "mw_p", "kw_p"]].round(4).to_string(index=False))
    print(f"\nWinner: {winner} | Saved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
