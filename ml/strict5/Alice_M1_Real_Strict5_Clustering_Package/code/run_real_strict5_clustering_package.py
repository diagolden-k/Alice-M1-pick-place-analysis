#!/usr/bin/env python3
"""Alice M1 Real (1st Left Arm) Strict5 Clustering & Quality Metric Package Generator."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.preprocessing import StandardScaler

plt.rcParams["font.family"] = "Malgun Gothic"
plt.rcParams["axes.unicode_minus"] = False

ROOT = Path(__file__).resolve().parents[4]
PKG = Path(__file__).resolve().parents[1]
DATA_DIR = PKG / "data"
FIG_DIR = PKG / "figures"
ART_DIR = PKG / "artifacts"
for d in (DATA_DIR, FIG_DIR, ART_DIR):
    d.mkdir(parents=True, exist_ok=True)

CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
STRICT5_PATH = ROOT / "ml" / "strict5" / "frozen" / "STRICT5_FEATURES.json"
SPLIT_PATH = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"

TEST8_EPS = {10, 15, 18, 26, 30, 34, 47, 48}

FEAT_META = {
    "approach_track_err_std": {
        "short": "접근 궤적 오차",
        "unit": "rad",
        "dir": "lower_better",
        "weight": 0.20,
        "penalty_label": "접근 흔들림 과다",
    },
    "novel_finger_sync_at_grasplift_mean": {
        "short": "파지 손가락 적응도",
        "unit": "rad",
        "dir": "higher_better",
        "weight": 0.20,
        "penalty_label": "그립 적응 부족",
    },
    "novel_lift_closure_slope": {
        "short": "들기 닫힘 유지 기울기",
        "unit": "rad/frame",
        "dir": "higher_better",
        "weight": 0.20,
        "penalty_label": "들기 중 그립 풀림",
    },
    "carry_right_vy_mean": {
        "short": "오른쪽 운반 속도",
        "unit": "m/s",
        "dir": "lower_better",  # more negative = stronger -Y carry_right motion
        "weight": 0.20,
        "penalty_label": "우측 운반 추진 부족",
    },
    "novel_post_release_omega_max": {
        "short": "개방 직후 회전 속도",
        "unit": "rad/s",
        "dir": "higher_better",
        "weight": 0.20,
        "penalty_label": "개방 후퇴 회전 미흡",
    },
}


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    sp = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / sp) if sp > 1e-12 else 0.0


def compute_utilities(df: pd.DataFrame, features: list[str], fit_mask: np.ndarray) -> tuple[pd.DataFrame, dict]:
    bounds = {}
    u_df = pd.DataFrame(index=df.index)
    for f in features:
        vals_fit = df.loc[fit_mask, f].to_numpy(float)
        q05 = float(np.nanquantile(vals_fit, 0.05))
        q95 = float(np.nanquantile(vals_fit, 0.95))
        span = max(q95 - q05, 1e-9)
        raw = df[f].to_numpy(float)
        if FEAT_META[f]["dir"] == "higher_better":
            u = np.clip((raw - q05) / span, 0.0, 1.0)
        else:
            u = np.clip((q95 - raw) / span, 0.0, 1.0)
        u_df[f"u_{f}"] = u
        bounds[f] = {"q05": q05, "q95": q95, **FEAT_META[f]}
    return u_df, bounds


def main() -> None:
    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    split_df = pd.read_csv(SPLIT_PATH)
    features = json.loads(STRICT5_PATH.read_text(encoding="utf-8"))["features"]

    df = (
        existing[["episode", "label"] + [c for c in features if c in existing.columns]]
        .merge(novel[["episode", "label"] + [c for c in features if c in novel.columns]], on=["episode", "label"])
        .merge(split_df[["episode", "split"]], on="episode")
        .sort_values("episode")
        .reset_index(drop=True)
    )
    df["is_test8"] = df["episode"].isin(TEST8_EPS).astype(int)

    X_raw = df[features].to_numpy(float)
    imp = SimpleImputer(strategy="median").fit(X_raw)
    X_imp = imp.transform(X_raw)
    scaler = StandardScaler().fit(X_imp)
    Z = scaler.transform(X_imp)
    z_df = pd.DataFrame(Z, columns=features)

    # 1. Joint Clustering (N=48, Ward k=4)
    ward_joint = AgglomerativeClustering(n_clusters=4, linkage="ward")
    raw_j = ward_joint.fit_predict(Z)
    # Order J0 (best/main success), J1 (alt success), J2 (approach fail), J3 (grip/lift fail)
    j_stats = []
    for cid in range(4):
        m = raw_j == cid
        j_stats.append((cid, float(df.loc[m, "label"].mean()), float(z_df.loc[m, "approach_track_err_std"].mean())))
    # Sort: highest success_rate first; among low success rates, higher track_err = J2(approach fail), other = J3(grip fail)
    succ_clusters = sorted([x for x in j_stats if x[1] >= 0.5], key=lambda x: (-x[1], z_df.loc[raw_j == x[0], "carry_right_vy_mean"].mean()))
    # Wait: let's order J0 = largest main success cluster, J1 = secondary success cluster, J2 = approach fail, J3 = grip/lift fail
    succ_clusters = sorted([x for x in j_stats if x[1] >= 0.5], key=lambda x: -int((raw_j == x[0]).sum()))
    fail_clusters = sorted([x for x in j_stats if x[1] < 0.5], key=lambda x: -x[2])
    j_order = [succ_clusters[0][0], succ_clusters[1][0], fail_clusters[0][0], fail_clusters[1][0]]
    j_map = {old: f"J{new_i}" for new_i, old in enumerate(j_order)}
    j_names = {
        "J0": "정석 · 안정 성공형",
        "J1": "완만 운반 · 파지 보상 성공형",
        "J2": "접근 불안정 실패형",
        "J3": "그립 · 들기 풀림 실패형",
    }
    df["joint_cluster"] = [j_map[c] for c in raw_j]
    df["joint_label"] = df["joint_cluster"].map(j_names)

    # Compute centroids in Z space for nearest-centroid demo predictor
    centroids = {jc: Z[df["joint_cluster"] == jc].mean(axis=0) for jc in sorted(j_names.keys())}

    # 2. Split Clustering: Fail (N=21, KMeans k=3) & Success (N=27, KMeans k=2)
    fail_mask = df["label"].to_numpy() == 0
    succ_mask = df["label"].to_numpy() == 1

    km_fail = KMeans(n_clusters=3, n_init=30, random_state=42).fit_predict(Z[fail_mask])
    f_stats = []
    for cid in range(3):
        m = km_fail == cid
        f_stats.append((cid, float(z_df.loc[fail_mask, "approach_track_err_std"].to_numpy()[m].mean()), float(z_df.loc[fail_mask, "novel_lift_closure_slope"].to_numpy()[m].mean())))
    # F0: extreme approach wobble (highest track_err), F1: lift slip (lowest lift_slope), F2: multi-defect
    f_f0 = max(f_stats, key=lambda x: x[1])[0]
    rem = [x for x in f_stats if x[0] != f_f0]
    f_f1 = min(rem, key=lambda x: x[2])[0]
    f_f2 = [x[0] for x in rem if x[0] != f_f1][0]
    f_map = {f_f0: "F0", f_f1: "F1", f_f2: "F2"}
    f_names = {
        "F0": "극단적 접근 흔들림 실패",
        "F1": "들기 중 그립 풀림 실패",
        "F2": "복합 파지·운반·릴리스 불량",
    }

    km_succ = KMeans(n_clusters=2, n_init=30, random_state=42).fit_predict(Z[succ_mask])
    s_vy = [(cid, float(z_df.loc[succ_mask, "carry_right_vy_mean"].to_numpy()[km_succ == cid].mean())) for cid in range(2)]
    s_s0 = min(s_vy, key=lambda x: x[1])[0]  # more negative carry_right_vy_mean = stronger core success
    s_s1 = 1 - s_s0
    s_map = {s_s0: "S0", s_s1: "S1"}
    s_names = {
        "S0": "정석 고안정 성공",
        "S1": "완만 운반·보상 성공",
    }

    split_cl = []
    split_lbl = []
    fi, si = 0, 0
    for lbl in df["label"]:
        if lbl == 0:
            code = f_map[km_fail[fi]]
            split_cl.append(code)
            split_lbl.append(f_names[code])
            fi += 1
        else:
            code = s_map[km_succ[si]]
            split_cl.append(code)
            split_lbl.append(s_names[code])
            si += 1
    df["split_cluster"] = split_cl
    df["split_label"] = split_lbl

    # 3. Leakage-free Quality Metric (Strict5_Q, 0~100) fit on explore (n=31) only
    explore_mask = (df["split"] == "explore").to_numpy()
    confirm_mask = (df["split"] == "confirm").to_numpy()
    test8_mask = (df["is_test8"] == 1).to_numpy()

    u_df, q_bounds = compute_utilities(df, features, explore_mask)
    for col in u_df.columns:
        df[col] = u_df[col]
    df["Strict5_Q"] = 100.0 * sum(FEAT_META[f]["weight"] * df[f"u_{f}"] for f in features)

    # Top 2 penalty reasons per episode
    penalties = []
    for idx, row in df.iterrows():
        scores = [(FEAT_META[f]["penalty_label"], float(row[f"u_{f}"] * 100.0)) for f in features]
        scores.sort(key=lambda x: x[1])
        penalties.append(f"{scores[0][0]}({scores[0][1]:.0f}), {scores[1][0]}({scores[1][1]:.0f})")
    df["top2_penalties"] = penalties

    # Save Profiles & Crosstab
    def build_profile_table(group_col: str, label_col: str, order: list[str]) -> pd.DataFrame:
        rows = []
        for g in order:
            m = df[group_col] == g
            sub = df[m]
            zsub = z_df[m]
            r = {
                "cluster": g,
                "name": sub[label_col].iloc[0],
                "n": int(len(sub)),
                "n_success": int(sub["label"].sum()),
                "n_fail": int((1 - sub["label"]).sum()),
                "success_rate": round(float(sub["label"].mean()), 3),
                "Strict5_Q_mean": round(float(sub["Strict5_Q"].mean()), 2),
                "Strict5_Q_std": round(float(sub["Strict5_Q"].std()), 2),
            }
            for f in features:
                r[f"{f}_raw_mean"] = round(float(sub[f].mean()), 4)
                r[f"{f}_z_mean"] = round(float(zsub[f].mean()), 3)
            r["episodes"] = ",".join(map(str, sub["episode"].tolist()))
            rows.append(r)
        return pd.DataFrame(rows)

    joint_prof = build_profile_table("joint_cluster", "joint_label", ["J0", "J1", "J2", "J3"])
    fail_prof = build_profile_table("split_cluster", "split_label", ["F0", "F1", "F2"])
    succ_prof = build_profile_table("split_cluster", "split_label", ["S0", "S1"])
    ctab = pd.crosstab(df["joint_cluster"], df["split_cluster"])[["S0", "S1", "F1", "F2", "F0"]]

    joint_prof.to_csv(DATA_DIR / "joint_cluster_profiles.csv", index=False)
    fail_prof.to_csv(DATA_DIR / "split_fail_profiles.csv", index=False)
    succ_prof.to_csv(DATA_DIR / "split_success_profiles.csv", index=False)
    ctab.to_csv(DATA_DIR / "crosstab_joint_vs_split.csv")

    # Quality Benchmark
    bench_rows = []
    for subset_name, mask in [
        ("All_48", np.ones(len(df), dtype=bool)),
        ("Explore_31 (fit)", explore_mask),
        ("Confirm_17 (held-out)", confirm_mask),
        ("Test8 (held-out)", test8_mask),
    ]:
        s = df.loc[mask, "Strict5_Q"].to_numpy()
        y_sub = df.loc[mask, "label"].to_numpy()
        auc = roc_auc_score(y_sub, s)
        s1, s0 = s[y_sub == 1], s[y_sub == 0]
        d_val = cohens_d(s1, s0)
        p_val = mannwhitneyu(s1, s0, alternative="greater").pvalue
        bench_rows.append({
            "subset": subset_name,
            "n": int(mask.sum()),
            "n_succ": int((y_sub == 1).sum()),
            "n_fail": int((y_sub == 0).sum()),
            "AUC": round(float(auc), 4),
            "succ_mean": round(float(s1.mean()), 2),
            "fail_mean": round(float(s0.mean()), 2),
            "gap": round(float(s1.mean() - s0.mean()), 2),
            "cohens_d": round(d_val, 3),
            "mannwhitney_p": float(f"{p_val:.3e}"),
        })
    bench_df = pd.DataFrame(bench_rows)
    bench_df.to_csv(DATA_DIR / "quality_metric_benchmark.csv", index=False)
    df.sort_values("Strict5_Q", ascending=False).to_csv(DATA_DIR / "episode_strict5_clustering_results.csv", index=False)

    # Save artifacts
    joblib.dump(
        {"features": features, "imputer": imp, "scaler": scaler, "centroids": centroids, "joint_names": j_names},
        ART_DIR / "strict5_clustering.joblib",
    )
    (ART_DIR / "strict5_quality_config.json").write_text(
        json.dumps({"features": features, "fit_split": "explore_31", "bounds": q_bounds}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # ---------------- FIGURES ----------------
    j_colors = {"J0": "#1f77b4", "J1": "#17becf", "J2": "#d62728", "J3": "#ff7f0e"}

    # Fig 1: Joint Clustering PCA + Z-score Profile
    pca = PCA(n_components=2, random_state=42)
    Z2 = pca.fit_transform(Z)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    for jc in ["J0", "J1", "J2", "J3"]:
        m = df["joint_cluster"] == jc
        m_s = m & (df["label"] == 1)
        m_f = m & (df["label"] == 0)
        axes[0].scatter(Z2[m_s, 0], Z2[m_s, 1], c=j_colors[jc], marker="o", s=75, edgecolor="k", lw=0.6, label=f"{jc} 성공 ({m_s.sum()})")
        axes[0].scatter(Z2[m_f, 0], Z2[m_f, 1], c=j_colors[jc], marker="X", s=95, edgecolor="k", lw=0.6, label=f"{jc} 실패 ({m_f.sum()})")
    for idx, r in df.iterrows():
        if r["episode"] in (2, 24, 44, 7, 10, 15):
            axes[0].annotate(f"EP{int(r['episode'])}", (Z2[idx, 0], Z2[idx, 1]), fontsize=8, xytext=(4, 4), textcoords="offset points")
    axes[0].set_title(f"Strict5 통합 클러스터링 (Ward k=4, Sil={silhouette_score(Z, raw_j):.3f})")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)")
    axes[0].legend(fontsize=7.5, ncol=2, loc="best")
    axes[0].grid(alpha=0.25)

    x_idx = np.arange(len(features))
    w = 0.19
    short_names = [FEAT_META[f]["short"] for f in features]
    for i, jc in enumerate(["J0", "J1", "J2", "J3"]):
        z_means = [float(z_df.loc[df["joint_cluster"] == jc, f].mean()) for f in features]
        axes[1].bar(x_idx + (i - 1.5) * w, z_means, width=w, color=j_colors[jc], label=f"{jc}: {j_names[jc]}")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_ylabel("표준화 평균 (z-score)")
    axes[1].set_title("군집별 5대 물리 피처 프로파일")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig1_joint_clustering.png", dpi=150)
    plt.close(fig)

    # Fig 2: Split Clustering (Fail F0/F1/F2 & Success S0/S1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    f_colors = {"F0": "#b2182b", "F1": "#ef8a62", "F2": "#fddbc7"}
    for i, fc in enumerate(["F0", "F1", "F2"]):
        z_means = [float(z_df.loc[df["split_cluster"] == fc, f].mean()) for f in features]
        axes[0].bar(x_idx + (i - 1) * 0.24, z_means, width=0.24, color=f_colors[fc], edgecolor="k", lw=0.4, label=f"{fc}: {f_names[fc]} (n={(df['split_cluster']==fc).sum()})")
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_xticks(x_idx)
    axes[0].set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.5)
    axes[0].set_title("실패 에피소드(N=21) 내부 3모드 (KMeans k=3)")
    axes[0].set_ylabel("z-score 평균")
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.25)

    s_colors = {"S0": "#2166ac", "S1": "#67a9cf"}
    for i, sc in enumerate(["S0", "S1"]):
        z_means = [float(z_df.loc[df["split_cluster"] == sc, f].mean()) for f in features]
        axes[1].bar(x_idx + (i - 0.5) * 0.30, z_means, width=0.30, color=s_colors[sc], edgecolor="k", lw=0.4, label=f"{sc}: {s_names[sc]} (n={(df['split_cluster']==sc).sum()})")
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_xticks(x_idx)
    axes[1].set_xticklabels(short_names, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_title("성공 에피소드(N=27) 내부 2유형 (KMeans k=2)")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig2_split_clustering.png", dpi=150)
    plt.close(fig)

    # Fig 3: Quality Score Benchmark & Distribution
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    s_succ = df.loc[df["label"] == 1, "Strict5_Q"]
    s_fail = df.loc[df["label"] == 0, "Strict5_Q"]
    bins = np.linspace(0, 100, 16)
    axes[0].hist(s_fail, bins=bins, alpha=0.65, color="#d62728", label=f"실패 (n=21, 평균 {s_fail.mean():.1f})")
    axes[0].hist(s_succ, bins=bins, alpha=0.65, color="#1f77b4", label=f"성공 (n=27, 평균 {s_succ.mean():.1f})")
    axes[0].axvline(s_fail.mean(), color="#b2182b", ls="--", lw=1.5)
    axes[0].axvline(s_succ.mean(), color="#084594", ls="--", lw=1.5)
    axes[0].set_xlabel("Strict5_Q 품질 점수 (0~100)")
    axes[0].set_ylabel("에피소드 수")
    axes[0].set_title(f"무누수 순수 물리 품질 점수 분포 (전체 AUC={bench_df.loc[0,'AUC']:.3f}, d={bench_df.loc[0,'cohens_d']:.2f})")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].bar(bench_df["subset"], bench_df["AUC"], color=["#4c72b0", "#55a868", "#dd8452", "#c44e52"], width=0.55)
    axes[1].axhline(0.5, color="gray", ls=":", label="무작위 기준 (0.50)")
    for i, v in enumerate(bench_df["AUC"]):
        axes[1].text(i, v + 0.015, f"{v:.3f}", ha="center", fontweight="bold")
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_title("데이터 분할별 Strict5_Q 판별 성능 (Explore-31 적합 고정)")
    axes[1].tick_params(axis="x", rotation=12)
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig3_quality_score_benchmark.png", dpi=150)
    plt.close(fig)

    # Fig 4: Cluster Alignment & Full 48 Ranking
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    j_order_list = ["J0", "J1", "J2", "J3"]
    box_data = [df.loc[df["joint_cluster"] == jc, "Strict5_Q"].to_numpy() for jc in j_order_list]
    bp = axes[0].boxplot(box_data, tick_labels=[f"{jc}\n(성공 {int(df.loc[df['joint_cluster']==jc,'label'].sum())}/{int((df['joint_cluster']==jc).sum())})" for jc in j_order_list], patch_artist=True)
    for patch, jc in zip(bp["boxes"], j_order_list):
        patch.set_facecolor(j_colors[jc])
        patch.set_alpha(0.65)
    kw_p = kruskal(*box_data).pvalue
    axes[0].set_ylabel("Strict5_Q 점수")
    axes[0].set_title(f"통합 군집별 품질 점수 정렬 (Kruskal p={kw_p:.2e})")
    axes[0].grid(axis="y", alpha=0.25)

    df_sorted = df.sort_values("Strict5_Q", ascending=True).reset_index(drop=True)
    bar_cols = ["#1f77b4" if l == 1 else "#d62728" for l in df_sorted["label"]]
    axes[1].barh(np.arange(len(df_sorted)), df_sorted["Strict5_Q"], color=bar_cols, alpha=0.85)
    axes[1].set_yticks(np.arange(len(df_sorted)))
    axes[1].set_yticklabels([f"EP{int(e)}" for e in df_sorted["episode"]], fontsize=6.5)
    axes[1].set_xlabel("Strict5_Q 점수")
    axes[1].set_title("전체 48개 에피소드 품질 점수 순위 (파랑=성공, 빨강=실패)")
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig4_cluster_alignment_ranking.png", dpi=150)
    plt.close(fig)

    # Fig 5: Structural Hard Episodes (EP2, EP24, EP44) vs Normal Means
    fig, ax = plt.subplots(figsize=(10, 4.8))
    hard_eps = [2, 24, 44]
    hard_colors = {2: "#1f77b4", 24: "#17becf", 44: "#d62728"}
    hard_labels = {2: "EP2 (실제 성공 · FN 오분류)", 24: "EP24 (실제 성공 · FN 오분류)", 44: "EP44 (실제 실패 · FP 오분류)"}
    for i, ep_id in enumerate(hard_eps):
        idx = df.index[df["episode"] == ep_id][0]
        vals = [float(z_df.loc[idx, f]) for f in features]
        ax.plot(x_idx, vals, marker="o", lw=2.2, color=hard_colors[ep_id], label=f"{hard_labels[ep_id]} [Q={df.loc[idx,'Strict5_Q']:.1f}]")
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_names, rotation=15, ha="right")
    ax.set_ylabel("z-score (전체 평균=0)")
    ax.set_title("구조적 하드 에피소드 3편 (EP2 · EP24 · EP44)의 5대 물리 지표 프로파일")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig5_hard_episodes_profile.png", dpi=150)
    plt.close(fig)

    print("=== DONE ===")
    print("Joint cluster profiles:\n", joint_prof[["cluster", "name", "n", "n_success", "n_fail", "success_rate", "Strict5_Q_mean"]].to_string(index=False))
    print("\nCrosstab:\n", ctab)
    print("\nQuality Benchmark:\n", bench_df.to_string(index=False))


if __name__ == "__main__":
    main()
