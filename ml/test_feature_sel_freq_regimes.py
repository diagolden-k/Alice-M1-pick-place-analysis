"""Feature selection frequency under fine-grained and heterogeneous splits.

Protocols
---------
A. Fine / small-train (잘게 나눔)
  - stratified K-fold with K in {6, 8, 12, 16}  → train sees ~83–94% but folds are thin
  - stratified small-train fractions {0.25, 0.30, 0.40} with many repeats
  - leave-one-out train selection (n-1)

B. Heterogeneous / dissimilar (이질적)
  - leave-one-similarity-cluster-out (n_clusters in {4, 6})
  - train on farthest-k neighbors (dissimilar NN), per test episode
  - stratified holdout of high mean-cosine-distance test packs

For every train fold we re-rank pool40 by |Cohen's d| and corr-prune top-k.
Reports per-protocol selection frequency and features that stay frequent
across both fine and dissimilar regimes.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, pairwise_distances
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
for cand in (
    Path("/agent/repos/alice-m1-pick-place-analysis"),
    Path("/workspace"),
    Path(__file__).resolve().parents[1],
):
    if (cand / "ml" / "outputs" / "expanded_physics_pool" / "pool_definitions.json").exists():
        ROOT = cand
        break

OUT = ROOT / "ml" / "outputs" / "feature_sel_freq_regimes"
OUT.mkdir(parents=True, exist_ok=True)

POOL_DEF = ROOT / "ml" / "outputs" / "expanded_physics_pool" / "pool_definitions.json"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
EP = ROOT / "viz" / "outputs" / "episode_phase_features.csv"
STABLE_JSON = ROOT / "ml" / "outputs" / "stable_features_tvt" / "stable_feature_list.json"

RANDOM_STATE = 42
TOP_K = 15
CORR_THR = 0.70
N_SMALL_REPEATS = 50
N_DISSIM_PACKS = 40


def cohens_d_abs(x: np.ndarray, y: np.ndarray) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    x1, x0 = x1[np.isfinite(x1)], x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return 0.0
    pooled = np.sqrt(
        ((len(x1) - 1) * np.var(x1, ddof=1) + (len(x0) - 1) * np.var(x0, ddof=1))
        / (len(x1) + len(x0) - 2)
    )
    if pooled < 1e-12:
        return 0.0
    return abs(float((np.mean(x1) - np.mean(x0)) / pooled))


def impute(X: np.ndarray) -> np.ndarray:
    Xc = X.copy()
    for j in range(Xc.shape[1]):
        col = Xc[:, j]
        m = np.isfinite(col)
        Xc[:, j] = np.where(m, col, np.nanmedian(col[m]) if m.any() else 0.0)
    return Xc


def corr_prune_topk(X: np.ndarray, d: np.ndarray, k: int, thr: float) -> list[int]:
    Xc = impute(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(Xc.T)
    corr = np.nan_to_num(corr, nan=0.0)
    kept: list[int] = []
    for j in np.argsort(d)[::-1]:
        if len(kept) >= k:
            break
        if any(abs(corr[j, i]) >= thr for i in kept):
            continue
        kept.append(int(j))
    return kept


def load_data():
    pools = json.loads(POOL_DEF.read_text())
    pool40 = pools["pool40"]
    if CACHE.exists():
        raw = pd.read_csv(CACHE)
        df = raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    else:
        df = pd.read_csv(EP)
        pool40 = [c for c in pool40 if c in df.columns]
    missing = [c for c in pool40 if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing features: {missing[:10]}")
    y = df["label"].to_numpy(int)
    X = df[pool40].to_numpy(float)
    episodes = df["episode"].to_numpy(int) if "episode" in df.columns else np.arange(len(df))
    return df, X, y, pool40, episodes


def select_on_train(X: np.ndarray, y: np.ndarray) -> list[int]:
    if len(np.unique(y)) < 2 or len(y) < 6:
        return []
    d = np.array([cohens_d_abs(X[:, j], y) for j in range(X.shape[1])])
    return corr_prune_topk(X, d, TOP_K, CORR_THR)


def eval_acc(X, y, tr, te, selected):
    if len(selected) < 2 or len(te) == 0 or len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
        return np.nan
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=0.3, max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE
                ),
            ),
        ]
    )
    pipe.fit(X[tr][:, selected], y[tr])
    return float(accuracy_score(y[te], pipe.predict(X[te][:, selected])))


def mean_pairwise(D: np.ndarray, idx: np.ndarray) -> float:
    if len(idx) < 2:
        return 0.0
    sub = D[np.ix_(idx, idx)]
    iu = np.triu_indices(len(idx), k=1)
    return float(sub[iu].mean())


def cross_mean(D: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return np.nan
    return float(D[np.ix_(a, b)].mean())


def build_dissimilar_nn_splits(D: np.ndarray, y: np.ndarray, k_train: int = 20):
    n = len(y)
    splits = []
    for i in range(n):
        order = np.argsort(D[i])
        order = order[order != i][::-1]  # farthest first
        chosen, n0, n1 = [], 0, 0
        t0, t1 = k_train // 2, k_train - k_train // 2
        for j in order:
            if y[j] == 0 and n0 < t0:
                chosen.append(j)
                n0 += 1
            elif y[j] == 1 and n1 < t1:
                chosen.append(j)
                n1 += 1
            if len(chosen) >= k_train:
                break
        if len(chosen) < k_train:
            for j in order:
                if j not in chosen:
                    chosen.append(j)
                if len(chosen) >= k_train:
                    break
        tr = np.array(chosen, dtype=int)
        if len(np.unique(y[tr])) < 2:
            continue
        splits.append((tr, np.array([i], dtype=int)))
    return splits


def build_high_distance_holdouts(D: np.ndarray, y: np.ndarray, test_frac: float = 0.30, n_packs: int = 40):
    """Repeatedly pick a stratified test pack that maximizes mean train↔test cosine distance."""
    n = len(y)
    rng = np.random.RandomState(RANDOM_STATE)
    # Candidate stratified packs via StratifiedShuffleSplit, keep the most dissimilar
    sss = StratifiedShuffleSplit(n_splits=max(200, n_packs * 8), test_size=test_frac, random_state=RANDOM_STATE)
    scored = []
    for tr, te in sss.split(np.zeros(n), y):
        scored.append((cross_mean(D, tr, te), tr, te))
    scored.sort(key=lambda t: t[0], reverse=True)
    # Deduplicate by test-set frozenset, keep top n_packs
    kept, seen = [], set()
    for cross, tr, te in scored:
        key = frozenset(te.tolist())
        if key in seen:
            continue
        seen.add(key)
        kept.append((tr, te, cross))
        if len(kept) >= n_packs:
            break
    # If still short, fill with random stratified
    while len(kept) < n_packs:
        seed = RANDOM_STATE + 1000 + len(kept)
        tr, te = next(StratifiedShuffleSplit(1, test_size=test_frac, random_state=seed).split(np.zeros(n), y))
        key = frozenset(te.tolist())
        if key in seen:
            continue
        seen.add(key)
        kept.append((tr, te, cross_mean(D, tr, te)))
    return kept


def run_protocol(name: str, regime: str, splits, X, y, names):
    """splits: iterable of (tr, te) or (tr, te, extra_meta)."""
    counts = defaultdict(int)
    n_ok = 0
    accs = []
    fold_rows = []
    jaccards = []
    selected_sets = []

    for fi, item in enumerate(splits):
        if len(item) == 2:
            tr, te = item
            extra = {}
        else:
            tr, te = item[0], item[1]
            extra = {"cross_dist": float(item[2])} if len(item) > 2 else {}
        selected = select_on_train(X[tr], y[tr])
        if len(selected) < 2:
            continue
        n_ok += 1
        sel_names = [names[j] for j in selected]
        selected_sets.append(set(sel_names))
        for nm in sel_names:
            counts[nm] += 1
        acc = eval_acc(X, y, tr, te, selected)
        if np.isfinite(acc):
            accs.append(acc)
        fold_rows.append(
            {
                "protocol": name,
                "regime": regime,
                "fold": fi,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "n_selected": len(sel_names),
                "test_acc": acc,
                "selected": ",".join(sel_names),
                **extra,
            }
        )

    # pairwise Jaccard among selected sets
    for i in range(len(selected_sets)):
        for j in range(i + 1, len(selected_sets)):
            a, b = selected_sets[i], selected_sets[j]
            jaccards.append(len(a & b) / max(1, len(a | b)))

    freq = {f: (counts[f] / n_ok if n_ok else 0.0) for f in names}
    summary = {
        "protocol": name,
        "regime": regime,
        "n_folds_ok": n_ok,
        "mean_n_train": float(np.mean([r["n_train"] for r in fold_rows])) if fold_rows else np.nan,
        "mean_n_test": float(np.mean([r["n_test"] for r in fold_rows])) if fold_rows else np.nan,
        "test_acc_mean": float(np.mean(accs)) if accs else np.nan,
        "test_acc_std": float(np.std(accs)) if accs else np.nan,
        "selection_jaccard_mean": float(np.mean(jaccards)) if jaccards else np.nan,
        "selection_jaccard_std": float(np.std(jaccards)) if jaccards else np.nan,
    }
    return freq, summary, fold_rows


def main():
    df, X, y, names, episodes = load_data()
    n = len(y)
    print(f"n={n} pool40={len(names)} top_k={TOP_K}")

    prior_stable = []
    if STABLE_JSON.exists():
        prior_stable = json.loads(STABLE_JSON.read_text()).get("features", [])

    # Similarity space for heterogeneous protocols
    Xs = StandardScaler().fit_transform(impute(X))
    D = pairwise_distances(Xs, metric="cosine")

    protocols = []  # (name, regime, splits)

    # ---- A. Fine / small-train ----
    for k in [6, 8, 12, 16]:
        # StratifiedKFold needs at least k samples per class
        min_class = int(min((y == 0).sum(), (y == 1).sum()))
        if k > min_class:
            print(f"skip fine_kfold_{k}: min_class={min_class}")
            continue
        splits = list(StratifiedKFold(k, shuffle=True, random_state=RANDOM_STATE).split(np.zeros(n), y))
        protocols.append((f"fine_kfold_{k}", "fine", splits))

    for frac in [0.25, 0.30, 0.40]:
        sss = StratifiedShuffleSplit(
            n_splits=N_SMALL_REPEATS, train_size=frac, random_state=RANDOM_STATE + int(frac * 1000)
        )
        splits = list(sss.split(np.zeros(n), y))
        protocols.append((f"fine_train_{int(frac*100)}pct", "fine", splits))

    # LOO: train on n-1
    loo = []
    for i in range(n):
        te = np.array([i], dtype=int)
        tr = np.array([j for j in range(n) if j != i], dtype=int)
        if len(np.unique(y[tr])) < 2:
            continue
        loo.append((tr, te))
    protocols.append(("fine_loo", "fine", loo))

    # ---- B. Heterogeneous / dissimilar ----
    for n_clusters in [4, 6]:
        clust = AgglomerativeClustering(n_clusters=n_clusters, metric="precomputed", linkage="average")
        labels_c = clust.fit_predict(D)
        # save cluster table once for n=4 and n=6
        rows = []
        for c in range(n_clusters):
            idx = np.where(labels_c == c)[0]
            rows.append(
                {
                    "n_clusters": n_clusters,
                    "cluster": int(c),
                    "n": int(len(idx)),
                    "n_success": int((y[idx] == 1).sum()),
                    "n_fail": int((y[idx] == 0).sum()),
                    "mean_within_cosine": mean_pairwise(D, idx),
                    "episodes": ",".join(map(str, episodes[idx].tolist())),
                }
            )
        pd.DataFrame(rows).to_csv(OUT / f"clusters_k{n_clusters}.csv", index=False)

        group_splits = []
        for c in sorted(np.unique(labels_c)):
            te = np.where(labels_c == c)[0]
            tr = np.where(labels_c != c)[0]
            if len(te) == 0 or len(np.unique(y[tr])) < 2:
                continue
            group_splits.append((tr, te, cross_mean(D, tr, te)))
        protocols.append((f"hetero_groupk_{n_clusters}", "hetero", group_splits))

    for k_train in [16, 24]:
        nn_splits = build_dissimilar_nn_splits(D, y, k_train=k_train)
        protocols.append((f"hetero_far_nn_k{k_train}", "hetero", nn_splits))

    for test_frac in [0.30, 0.40]:
        packs = build_high_distance_holdouts(D, y, test_frac=test_frac, n_packs=N_DISSIM_PACKS)
        protocols.append((f"hetero_highdist_test{int(test_frac*100)}", "hetero", packs))

    # ---- Run all ----
    all_freq = {}  # protocol -> {feature: freq}
    proto_summaries = []
    all_fold_rows = []

    for name, regime, splits in protocols:
        freq, summary, fold_rows = run_protocol(name, regime, splits, X, y, names)
        all_freq[name] = freq
        proto_summaries.append(summary)
        all_fold_rows.extend(fold_rows)
        print(
            f"{name:28s} regime={regime:5s} folds={summary['n_folds_ok']:3d} "
            f"n_tr≈{summary['mean_n_train']:.1f} acc={summary['test_acc_mean']:.3f}±"
            f"{summary.get('test_acc_std', float('nan')):.3f} "
            f"jac={summary['selection_jaccard_mean']:.3f}"
        )

    # Frequency table
    freq_df = pd.DataFrame({"feature": names})
    for name, _regime, _ in protocols:
        freq_df[name] = [all_freq[name][f] for f in names]

    fine_cols = [c for c in freq_df.columns if c.startswith("fine_")]
    hetero_cols = [c for c in freq_df.columns if c.startswith("hetero_")]
    freq_df["mean_fine"] = freq_df[fine_cols].mean(axis=1)
    freq_df["min_fine"] = freq_df[fine_cols].min(axis=1)
    freq_df["mean_hetero"] = freq_df[hetero_cols].mean(axis=1)
    freq_df["min_hetero"] = freq_df[hetero_cols].min(axis=1)
    freq_df["mean_all"] = freq_df[fine_cols + hetero_cols].mean(axis=1)
    freq_df["min_all"] = freq_df[fine_cols + hetero_cols].min(axis=1)
    freq_df["prior_stable9"] = freq_df["feature"].isin(prior_stable).astype(int)

    # Consensus: frequent in BOTH regimes
    freq_df["consensus_fine_hetero"] = (
        (freq_df["min_fine"] >= 0.50) & (freq_df["min_hetero"] >= 0.50)
    ).astype(int)
    freq_df["strong_consensus"] = (
        (freq_df["min_fine"] >= 0.60) & (freq_df["min_hetero"] >= 0.60)
    ).astype(int)

    freq_df = freq_df.sort_values(["strong_consensus", "consensus_fine_hetero", "mean_all"], ascending=False)
    freq_df.to_csv(OUT / "feature_sel_freq_by_protocol.csv", index=False)

    proto_sum = pd.DataFrame(proto_summaries)
    proto_sum.to_csv(OUT / "protocol_summary.csv", index=False)
    pd.DataFrame(all_fold_rows).to_csv(OUT / "fold_selections_raw.csv", index=False)

    consensus = freq_df[freq_df["consensus_fine_hetero"] == 1]["feature"].tolist()
    strong = freq_df[freq_df["strong_consensus"] == 1]["feature"].tolist()
    fine_only = freq_df[(freq_df["min_fine"] >= 0.60) & (freq_df["min_hetero"] < 0.50)]["feature"].tolist()
    hetero_only = freq_df[(freq_df["min_hetero"] >= 0.60) & (freq_df["min_fine"] < 0.50)]["feature"].tolist()

    # Compare to prior stable-9
    prior_set = set(prior_stable)
    consensus_set = set(consensus)
    summary = {
        "n_episodes": int(n),
        "top_k": TOP_K,
        "corr_thr": CORR_THR,
        "protocols": proto_summaries,
        "consensus_min50_both_regimes": consensus,
        "strong_consensus_min60_both_regimes": strong,
        "fine_stable_but_hetero_fragile": fine_only,
        "hetero_stable_but_fine_fragile": hetero_only,
        "prior_stable9": prior_stable,
        "prior_stable9_in_consensus": sorted(prior_set & consensus_set),
        "prior_stable9_missing_from_consensus": sorted(prior_set - consensus_set),
        "new_in_consensus_not_prior_stable9": sorted(consensus_set - prior_set),
        "interpretation": [
            "Fine protocols stress selection with thin/small trains (high-K, 25–40% train, LOO).",
            "Hetero protocols stress selection when train and test live in different neighborhoods.",
            "Features with high min_freq in BOTH regimes are the most trustworthy mechanism candidates.",
            "Features that only survive fine/random splits but drop under hetero may be neighborhood-specific.",
        ],
    }
    (OUT / "regime_selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- Plots ----
    # 1) protocol accuracy + jaccard
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    order = proto_sum["protocol"].tolist()
    colors = ["#457b9d" if r == "fine" else "#e76f51" for r in proto_sum["regime"]]
    axes[0].bar(range(len(order)), proto_sum["test_acc_mean"], yerr=proto_sum["test_acc_std"], color=colors, capsize=3)
    axes[0].set_xticks(range(len(order)))
    axes[0].set_xticklabels(order, rotation=40, ha="right", fontsize=7)
    axes[0].set_ylim(0.4, 1.0)
    axes[0].set_ylabel("honest LogReg test acc")
    axes[0].set_title("Accuracy by split regime")
    axes[1].bar(range(len(order)), proto_sum["selection_jaccard_mean"], color=colors)
    axes[1].set_xticks(range(len(order)))
    axes[1].set_xticklabels(order, rotation=40, ha="right", fontsize=7)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("pairwise selection Jaccard")
    axes[1].set_title("Feature-set stability within protocol")
    fig.tight_layout()
    fig.savefig(OUT / "plot_protocol_acc_jaccard.png", dpi=140)
    plt.close(fig)

    # 2) scatter mean_fine vs mean_hetero
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.scatter(freq_df["mean_fine"], freq_df["mean_hetero"], c="#264653", s=35, alpha=0.85)
    for _, row in freq_df.iterrows():
        if row["consensus_fine_hetero"] or row["mean_all"] >= 0.55:
            ax.annotate(row["feature"], (row["mean_fine"], row["mean_hetero"]), fontsize=6, alpha=0.85)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.axvline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("mean selection freq (fine / small-train)")
    ax.set_ylabel("mean selection freq (hetero / dissimilar)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Which features survive both fine and dissimilar splits?")
    fig.tight_layout()
    fig.savefig(OUT / "plot_fine_vs_hetero_scatter.png", dpi=140)
    plt.close(fig)

    # 3) heatmap top features × protocols
    show = freq_df.head(18)["feature"].tolist()
    mat = freq_df.set_index("feature").loc[show, fine_cols + hetero_cols]
    fig, ax = plt.subplots(figsize=(12, 6.5))
    im = ax.imshow(mat.to_numpy(), aspect="auto", cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_yticks(range(len(show)))
    ax.set_yticklabels(show, fontsize=8)
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels(mat.columns, rotation=40, ha="right", fontsize=7)
    ax.set_title("Selection frequency heatmap (top by mean_all)")
    fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
    fig.tight_layout()
    fig.savefig(OUT / "plot_sel_freq_heatmap.png", dpi=140)
    plt.close(fig)

    # 4) consensus bars
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = freq_df.sort_values("mean_all", ascending=True).tail(20)
    ax.barh(sub["feature"], sub["mean_fine"], height=0.35, label="fine mean", color="#457b9d")
    ax.barh(
        np.arange(len(sub)) + 0.35,
        sub["mean_hetero"],
        height=0.35,
        label="hetero mean",
        color="#e76f51",
    )
    ax.set_yticks(np.arange(len(sub)) + 0.175)
    ax.set_yticklabels(sub["feature"], fontsize=8)
    ax.set_xlim(0, 1.05)
    ax.axvline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("selection frequency")
    ax.set_title("Top features: fine vs hetero selection frequency")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "plot_top_fine_vs_hetero_bars.png", dpi=140)
    plt.close(fig)

    # Report
    top_view = freq_df[
        [
            "feature",
            "mean_fine",
            "min_fine",
            "mean_hetero",
            "min_hetero",
            "mean_all",
            "min_all",
            "consensus_fine_hetero",
            "strong_consensus",
            "prior_stable9",
        ]
    ].head(25)

    md = [
        "# Feature selection frequency: fine vs heterogeneous splits",
        "",
        f"- Episodes={n}, pool40, select k={TOP_K}, corr prune ≥{CORR_THR}",
        f"- Fine protocols: {', '.join(fine_cols)}",
        f"- Hetero protocols: {', '.join(hetero_cols)}",
        "",
        "## Protocol summary",
        "",
        proto_sum.to_string(index=False),
        "",
        "## Strong consensus (min≥0.60 in BOTH fine and hetero)",
        "",
        ", ".join(strong) or "(none)",
        "",
        "## Consensus (min≥0.50 in BOTH regimes)",
        "",
        ", ".join(consensus) or "(none)",
        "",
        "## Prior stable-9 overlap",
        "",
        f"- in consensus: {', '.join(sorted(prior_set & consensus_set)) or '(none)'}",
        f"- missing from consensus: {', '.join(sorted(prior_set - consensus_set)) or '(none)'}",
        f"- new consensus not in prior stable-9: {', '.join(sorted(consensus_set - prior_set)) or '(none)'}",
        "",
        "## Fine-stable but hetero-fragile",
        "",
        ", ".join(fine_only) or "(none)",
        "",
        "## Hetero-stable but fine-fragile",
        "",
        ", ".join(hetero_only) or "(none)",
        "",
        "## Top features",
        "",
        top_view.to_string(index=False),
        "",
    ]
    (OUT / "regime_selection_report.md").write_text("\n".join(md), encoding="utf-8")

    print("\n=== Consensus (min≥0.50 both) ===")
    print(consensus)
    print("=== Strong consensus (min≥0.60 both) ===")
    print(strong)
    print("=== Prior stable-9 missing from consensus ===")
    print(sorted(prior_set - consensus_set))
    print("\nTop table:")
    print(top_view.to_string(index=False))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
