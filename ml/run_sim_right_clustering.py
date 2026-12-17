#!/usr/bin/env python3
"""Compare Joint (All N=43) vs Split (Fail N=26 & Success N=17) Clustering on 2nd Sim Data.

Outputs saved to ``ml/outputs/sim_right/clustering/``:
  - joint_model_selection.csv
  - split_fail_model_selection.csv
  - split_success_model_selection.csv
  - joint_cluster_profiles.csv
  - split_fail_profiles.csv
  - split_success_profiles.csv
  - episode_cluster_assignments.csv
  - crosstab_joint_vs_split.csv
  - clustering_summary.json
  - fig1_joint_clustering.png
  - fig2_split_clustering.png
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
IN_CSV = ROOT / "ml" / "outputs" / "sim_right" / "improvements" / "all_43_features_merged.csv"
OUT_DIR = ROOT / "ml" / "outputs" / "sim_right" / "clustering"

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

# 6 physically distinct continuous features across 4 axes
# (log1p on trans_energy prevents EP35 extreme outlier from forming a singleton cluster)
RAW_CLUSTER_COLS = [
    "rep_hold_cancel",
    "rep_rel_tilt_deg",
    "palm_motion_onset_relative_to_opening_complete_s",
    "log_release_trans_energy",
    "rep_hold_elbow_wrist",
    "grasp_max_hand_closure",
]

SHORT_LABELS = {
    "rep_hold_cancel": "회전 상쇄율 K",
    "rep_rel_tilt_deg": "개방 기울기(°)",
    "palm_motion_onset_relative_to_opening_complete_s": "개방 대비 이동시각",
    "log_release_trans_energy": "개방 병진에너지(log)",
    "rep_hold_elbow_wrist": "팔꿈치-손목 협응 C",
    "grasp_max_hand_closure": "최대 손 닫힘",
}


def robust_scale_clip(arr: np.ndarray, clip: float = 2.5) -> np.ndarray:
    """Robust-scale features and winsorize extreme outliers (e.g. EP03/EP11) to prevent singleton clusters."""
    med = np.median(arr, axis=0)
    q75, q25 = np.percentile(arr, [75, 25], axis=0)
    iqr = q75 - q25
    # Fallback to std when IQR is near 0 (e.g. onset_relative_s is 0 for most episodes)
    scale = np.where(iqr > 1e-6, iqr / 1.349, np.maximum(np.std(arr, axis=0), 1e-6))
    z = (arr - med) / scale
    return np.clip(z, -clip, clip)
def fit_cluster(X: np.ndarray, method: str, k: int, seed: int = 42) -> np.ndarray:
    if method == "kmeans":
        return KMeans(n_clusters=k, n_init=30, random_state=seed).fit_predict(X)
    if method == "gmm":
        return GaussianMixture(n_components=k, covariance_type="diag", n_init=20, random_state=seed).fit_predict(X)
    if method == "ward":
        return AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(X)
    raise ValueError(method)


def bootstrap_stability(X: np.ndarray, method: str, k: int, base_labels: np.ndarray, n_boot: int = 40) -> float:
    rng = np.random.default_rng(42)
    aris = []
    n = len(X)
    for b in range(n_boot):
        idx = rng.choice(n, size=int(round(0.85 * n)), replace=False)
        try:
            sub_lbl = fit_cluster(X[idx], method, k, seed=b)
            aris.append(adjusted_rand_score(base_labels[idx], sub_lbl))
        except Exception:
            continue
    return float(np.mean(aris)) if aris else 0.0


def evaluate_grid(X: np.ndarray, k_list: list[int], y_true: np.ndarray | None = None, min_size: int = 3) -> pd.DataFrame:
    rows = []
    for method in ("kmeans", "gmm", "ward"):
        for k in k_list:
            lbl = fit_cluster(X, method, k, seed=42)
            counts = np.bincount(lbl)
            if len(counts) < k:
                continue
            sil = float(silhouette_score(X, lbl))
            dbi = float(davies_bouldin_score(X, lbl))
            chi = float(calinski_harabasz_score(X, lbl))
            stab = bootstrap_stability(X, method, k, lbl, n_boot=40)
            min_c = int(counts.min())
            min_f = float(min_c / len(X))
            row = {
                "method": method,
                "k": k,
                "silhouette": sil,
                "davies_bouldin": dbi,
                "calinski_harabasz": chi,
                "boot_ari": stab,
                "min_size": min_c,
                "min_frac": min_f,
                "valid_size": min_c >= min_size,
                "sizes": str(sorted(counts.tolist(), reverse=True)),
            }
            if y_true is not None and len(np.unique(y_true)) > 1:
                row["ari_vs_label"] = float(adjusted_rand_score(y_true, lbl))
                row["nmi_vs_label"] = float(normalized_mutual_info_score(y_true, lbl))
            # Composite score: silhouette + bootstrap stability (penalize tiny clusters)
            row["composite"] = (0.5 * sil + 0.5 * stab) if min_c >= min_size else -1.0
            rows.append(row)
    return pd.DataFrame(rows).sort_values("composite", ascending=False).reset_index(drop=True)


def summarize_clusters(df_sub: pd.DataFrame, X_std: np.ndarray, labels: np.ndarray, prefix: str) -> pd.DataFrame:
    rows = []
    for c in sorted(np.unique(labels)):
        mask = labels == c
        sub = df_sub[mask]
        z_means = X_std[mask].mean(axis=0)
        # Representative episode (closest to cluster centroid in standardized space)
        centroid = X_std[mask].mean(axis=0)
        dists = np.linalg.norm(X_std[mask] - centroid, axis=1)
        rep_eps = sub.iloc[np.argsort(dists)[:3]]["episode"].astype(int).tolist()

        row = {
            "cluster": f"{prefix}{c}",
            "n": int(mask.sum()),
            "frac": float(mask.mean()),
            "n_success": int(sub["label"].sum()),
            "n_fail": int((sub["label"] == 0).sum()),
            "success_rate": float(sub["label"].mean()),
            "n_scene_A": int((sub["episode"] <= 24).sum()),
            "n_scene_B": int((sub["episode"] >= 25).sum()),
            "onset_detected_rate": float(sub["palm_motion_onset_detected"].mean()),
            "rep_episodes": ",".join(f"EP{e:02d}" for e in rep_eps),
        }
        for i, col in enumerate(RAW_CLUSTER_COLS):
            row[f"mean_{col}"] = float(sub[col].mean())
            row[f"z_{col}"] = float(z_means[i])
        rows.append(row)
    out = pd.DataFrame(rows).sort_values("success_rate", ascending=False).reset_index(drop=True)
    return out


def plot_joint(df: pd.DataFrame, X_std: np.ndarray, labels: np.ndarray, prof: pd.DataFrame, out_path: Path) -> None:
    # Map raw cluster id to sorted order in prof
    order_map = {int(c.replace("J", "")): i for i, c in enumerate(prof["cluster"])}
    mapped = np.array([order_map[l] for l in labels])
    palette = ["#0E6251", "#148F77", "#D35400", "#8E44AD", "#2980B9"]

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X_std)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1.05, 1.25]})
    for idx in range(len(prof)):
        m = mapped == idx
        cname = f"J{idx} (n={m.sum()}, 성공 {prof.iloc[idx]['success_rate']*100:.0f}%)"
        for lbl, mk in [(1, "o"), (0, "^")]:
            mm = m & (df["label"].to_numpy() == lbl)
            if mm.any():
                ax1.scatter(
                    coords[mm, 0], coords[mm, 1],
                    c=palette[idx % len(palette)], marker=mk, s=75, alpha=0.88,
                    edgecolors="black" if lbl == 1 else "white", lw=0.7,
                    label=cname if lbl == 1 else None,
                )
        # Ensure legend even if cluster has 0 successes
        if not (m & (df["label"].to_numpy() == 1)).any():
            ax1.scatter([], [], c=palette[idx % len(palette)], marker="^", s=75, label=cname)

    for i, ep in enumerate(df["episode"].astype(int)):
        ax1.annotate(f"{ep:02d}", (coords[i, 0] + 0.08, coords[i, 1] + 0.06), fontsize=6.8, color="#34495E")
    ax1.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)", fontsize=9)
    ax1.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)", fontsize=9)
    ax1.set_title("A. 전체 통합 클러스터링 PCA (원=성공, 삼각형=실패)", fontsize=10, fontweight="bold", color="#0E6251")
    ax1.grid(alpha=0.25)
    ax1.legend(loc="best", fontsize=7.5, frameon=True)

    # Heatmap of z-scores
    z_cols = [f"z_{c}" for c in RAW_CLUSTER_COLS]
    mat = prof[z_cols].to_numpy(float)
    im = ax2.imshow(mat, cmap="RdYlGn", vmin=-1.5, vmax=1.5, aspect="auto")
    ax2.set_xticks(np.arange(len(RAW_CLUSTER_COLS)))
    ax2.set_xticklabels([SHORT_LABELS[c] for c in RAW_CLUSTER_COLS], rotation=22, ha="right", fontsize=8)
    ylabels = [f"J{i} (n={int(r['n'])}, 성공 {r['success_rate']*100:.0f}%)" for i, r in prof.iterrows()]
    ax2.set_yticks(np.arange(len(prof)))
    ax2.set_yticklabels(ylabels, fontsize=8.5)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax2.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color="#1B2631")
    ax2.set_title("통합 군집별 표준화 피처 프로파일 (z-score)", fontsize=10, fontweight="bold", color="#0E6251")
    fig.colorbar(im, ax=ax2, fraction=0.04, pad=0.03)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_split(prof_fail: pd.DataFrame, prof_succ: pd.DataFrame, out_path: Path) -> None:
    z_cols = [f"z_{c}" for c in RAW_CLUSTER_COLS]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.0))

    for ax, prof, title, prefix in [
        (ax1, prof_fail, "B-1. 실패(N=26) 세부 군집 z-score (실패 내부 기준)", "F"),
        (ax2, prof_succ, "B-2. 성공(N=17) 세부 군집 z-score (성공 내부 기준)", "S"),
    ]:
        mat = prof[z_cols].to_numpy(float)
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-1.5, vmax=1.5, aspect="auto")
        ax.set_xticks(np.arange(len(RAW_CLUSTER_COLS)))
        ax.set_xticklabels([SHORT_LABELS[c] for c in RAW_CLUSTER_COLS], rotation=24, ha="right", fontsize=8)
        ylabels = [
            f"{prefix}{i} (n={int(r['n'])}, A:{int(r['n_scene_A'])}/B:{int(r['n_scene_B'])})"
            for i, r in prof.iterrows()
        ]
        ax.set_yticks(np.arange(len(prof)))
        ax.set_yticklabels(ylabels, fontsize=8.5)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:+.2f}", ha="center", va="center", fontsize=8, fontweight="bold", color="#1B2631")
        ax.set_title(title, fontsize=9.8, fontweight="bold", color="#0E6251")
        fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    plt.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_CSV)
    df["episode"] = df["episode"].astype(int)
    df["label"] = df["label"].astype(int)
    df["log_release_trans_energy"] = np.log1p(np.maximum(df["rep_release_trans_energy"].to_numpy(float), 0.0))

    # ── Experiment A: Joint Clustering (N=43) ──
    X_all = robust_scale_clip(df[RAW_CLUSTER_COLS].to_numpy(float), clip=2.5)
    grid_joint = evaluate_grid(X_all, k_list=[3, 4, 5], y_true=df["label"].to_numpy(int), min_size=4)
    grid_joint.to_csv(OUT_DIR / "joint_model_selection.csv", index=False)

    best_j = grid_joint.iloc[0]
    j_method, j_k = str(best_j["method"]), int(best_j["k"])
    j_raw_lbl = fit_cluster(X_all, j_method, j_k, seed=42)
    prof_joint = summarize_clusters(df, X_all, j_raw_lbl, prefix="J")
    j_map = {int(c.replace("J", "")): f"J{i}" for i, c in enumerate(prof_joint["cluster"])}
    prof_joint["cluster"] = [f"J{i}" for i in range(len(prof_joint))]
    df["joint_cluster"] = [j_map[l] for l in j_raw_lbl]

    # ── Experiment B-1: Fail-only Sub-clustering (N=26) ──
    df_fail = df[df["label"] == 0].reset_index(drop=True)
    X_fail = robust_scale_clip(df_fail[RAW_CLUSTER_COLS].to_numpy(float), clip=2.5)
    grid_fail = evaluate_grid(X_fail, k_list=[2, 3, 4], y_true=None, min_size=4)
    grid_fail.to_csv(OUT_DIR / "split_fail_model_selection.csv", index=False)

    best_f = grid_fail.iloc[0]
    f_method, f_k = str(best_f["method"]), int(best_f["k"])
    f_raw_lbl = fit_cluster(X_fail, f_method, f_k, seed=42)
    prof_fail = summarize_clusters(df_fail, X_fail, f_raw_lbl, prefix="F")
    prof_fail = prof_fail.sort_values("onset_detected_rate", ascending=False).reset_index(drop=True)
    f_map = {int(c.replace("F", "")): f"F{i}" for i, c in enumerate(prof_fail["cluster"])}
    prof_fail["cluster"] = [f"F{i}" for i in range(len(prof_fail))]
    df_fail["split_cluster"] = [f_map[l] for l in f_raw_lbl]

    # ── Experiment B-2: Success-only Sub-clustering (N=17) ──
    df_succ = df[df["label"] == 1].reset_index(drop=True)
    X_succ = robust_scale_clip(df_succ[RAW_CLUSTER_COLS].to_numpy(float), clip=2.5)
    grid_succ = evaluate_grid(X_succ, k_list=[2, 3], y_true=None, min_size=4)
    grid_succ.to_csv(OUT_DIR / "split_success_model_selection.csv", index=False)

    best_s = grid_succ.iloc[0]
    s_method, s_k = str(best_s["method"]), int(best_s["k"])
    s_raw_lbl = fit_cluster(X_succ, s_method, s_k, seed=42)
    prof_succ = summarize_clusters(df_succ, X_succ, s_raw_lbl, prefix="S")
    prof_succ = prof_succ.sort_values("mean_rep_hold_cancel", ascending=False).reset_index(drop=True)
    s_map = {int(c.replace("S", "")): f"S{i}" for i, c in enumerate(prof_succ["cluster"])}
    prof_succ["cluster"] = [f"S{i}" for i in range(len(prof_succ))]
    df_succ["split_cluster"] = [s_map[l] for l in s_raw_lbl]

    # Merge split_cluster back to df
    split_map = dict(zip(df_fail["episode"], df_fail["split_cluster"]))
    split_map.update(dict(zip(df_succ["episode"], df_succ["split_cluster"])))
    df["split_cluster"] = df["episode"].map(split_map)

    # Save profiles & crosstab
    prof_joint.to_csv(OUT_DIR / "joint_cluster_profiles.csv", index=False)
    prof_fail.to_csv(OUT_DIR / "split_fail_profiles.csv", index=False)
    prof_succ.to_csv(OUT_DIR / "split_success_profiles.csv", index=False)
    df[["episode", "label", "joint_cluster", "split_cluster", *RAW_CLUSTER_COLS, "palm_motion_onset_detected"]].to_csv(
        OUT_DIR / "episode_cluster_assignments.csv", index=False
    )

    ct = pd.crosstab(df["joint_cluster"], df["split_cluster"], margins=True)
    ct.to_csv(OUT_DIR / "crosstab_joint_vs_split.csv")

    plot_joint(df, X_all, j_raw_lbl, prof_joint, OUT_DIR / "fig1_joint_clustering.png")
    plot_split(prof_fail, prof_succ, OUT_DIR / "fig2_split_clustering.png")

    summary = {
        "joint_best": {"method": j_method, "k": j_k, "silhouette": float(best_j["silhouette"]), "boot_ari": float(best_j["boot_ari"]), "ari_vs_label": float(best_j["ari_vs_label"]), "nmi_vs_label": float(best_j["nmi_vs_label"])},
        "split_fail_best": {"method": f_method, "k": f_k, "silhouette": float(best_f["silhouette"]), "boot_ari": float(best_f["boot_ari"])},
        "split_succ_best": {"method": s_method, "k": s_k, "silhouette": float(best_s["silhouette"]), "boot_ari": float(best_s["boot_ari"])},
    }
    (OUT_DIR / "clustering_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("=== EXPERIMENT A: JOINT CLUSTERING (N=43) — Top 5 ===")
    print(grid_joint.head(5)[["method", "k", "silhouette", "boot_ari", "ari_vs_label", "min_size", "sizes"]].to_string(index=False))
    print(f"\nChosen Joint: {j_method} k={j_k}")
    print(prof_joint[["cluster", "n", "n_success", "n_fail", "success_rate", "n_scene_A", "n_scene_B", "onset_detected_rate", "rep_episodes"]].to_string(index=False))
    print("\nJoint z-scores:")
    print(prof_joint[["cluster", *[f"z_{c}" for c in RAW_CLUSTER_COLS]]].round(2).to_string(index=False))

    print("\n=== EXPERIMENT B-1: FAIL-ONLY SUB-CLUSTERING (N=26) — Top 5 ===")
    print(grid_fail.head(5)[["method", "k", "silhouette", "boot_ari", "min_size", "sizes"]].to_string(index=False))
    print(f"\nChosen Fail: {f_method} k={f_k}")
    print(prof_fail[["cluster", "n", "n_scene_A", "n_scene_B", "onset_detected_rate", "rep_episodes"]].to_string(index=False))
    print(prof_fail[["cluster", *[f"mean_{c}" for c in RAW_CLUSTER_COLS]]].round(3).to_string(index=False))

    print("\n=== EXPERIMENT B-2: SUCCESS-ONLY SUB-CLUSTERING (N=17) — Top 5 ===")
    print(grid_succ.head(5)[["method", "k", "silhouette", "boot_ari", "min_size", "sizes"]].to_string(index=False))
    print(f"\nChosen Success: {s_method} k={s_k}")
    print(prof_succ[["cluster", "n", "n_scene_A", "n_scene_B", "onset_detected_rate", "rep_episodes"]].to_string(index=False))
    print(prof_succ[["cluster", *[f"mean_{c}" for c in RAW_CLUSTER_COLS]]].round(3).to_string(index=False))

    print("\n=== CROSSTAB: JOINT (rows) vs SPLIT (cols) ===")
    print(ct.to_string())


if __name__ == "__main__":
    main()
