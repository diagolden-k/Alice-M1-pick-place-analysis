"""Feature stability under partial-data resampling (overfit check).

Repeatedly draw stratified subsets of the 48 episodes (fractions 50/60/70/80/90%),
re-rank pool40 features by |Cohen's d| and re-run corr-pruned top-k selection.
Reports how often each feature appears / how ranks move vs the full-data ranking.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

ROOT = Path("/workspace") if Path("/workspace/ml").exists() else Path("/agent/repos/alice-m1-pick-place-analysis")
# prefer agent repo if both; use cwd-relative discovery
for cand in (
    Path("/agent/repos/alice-m1-pick-place-analysis"),
    Path("/workspace"),
    Path(__file__).resolve().parents[1],
):
    if (cand / "ml" / "outputs" / "expanded_physics_pool" / "pool_definitions.json").exists():
        ROOT = cand
        break

OUT = ROOT / "ml" / "outputs" / "subset_feature_stability"
OUT.mkdir(parents=True, exist_ok=True)

POOL_DEF = ROOT / "ml" / "outputs" / "expanded_physics_pool" / "pool_definitions.json"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
EP = ROOT / "viz" / "outputs" / "episode_phase_features.csv"
RANDOM_STATE = 42

FRACTIONS = [0.50, 0.60, 0.70, 0.80, 0.90]
N_REPEATS = 40
TOP_K = 15
CORR_THR = 0.70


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
        # only phase features available
        pool40 = [c for c in pool40 if c in df.columns]
    missing = [c for c in pool40 if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing features: {missing[:10]}")
    y = df["label"].to_numpy(int)
    X = df[pool40].to_numpy(float)
    return df, X, y, pool40


def full_data_reference(X, y, names):
    d = np.array([cohens_d_abs(X[:, j], y) for j in range(X.shape[1])])
    order = np.argsort(d)[::-1]
    selected = corr_prune_topk(X, d, TOP_K, CORR_THR)
    return {
        "abs_d": {names[j]: float(d[j]) for j in range(len(names))},
        "rank": {names[j]: int(r + 1) for r, j in enumerate(order)},
        "selected_corr15": [names[j] for j in selected],
        "ordered_by_d": [names[j] for j in order],
    }


def main():
    df, X, y, names = load_data()
    n = len(y)
    print(f"n={n} pool40={len(names)} repeats={N_REPEATS} fractions={FRACTIONS}")

    ref = full_data_reference(X, y, names)
    (OUT / "full_data_reference.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")

    # frequency counts: feature -> frac -> selected count / rank sum
    select_counts = {f: {fr: 0 for fr in FRACTIONS} for f in names}
    rank_lists = {f: {fr: [] for fr in FRACTIONS} for f in names}
    d_lists = {f: {fr: [] for fr in FRACTIONS} for f in names}
    jaccard_rows = []
    acc_rows = []

    ref_set = set(ref["selected_corr15"])

    for frac in FRACTIONS:
        # stratified subset size
        sss = StratifiedShuffleSplit(
            n_splits=N_REPEATS,
            train_size=frac,
            random_state=RANDOM_STATE + int(frac * 100),
        )
        for rep, (idx, _) in enumerate(sss.split(X, y)):
            Xs, ys = X[idx], y[idx]
            if len(np.unique(ys)) < 2:
                continue
            d = np.array([cohens_d_abs(Xs[:, j], ys) for j in range(Xs.shape[1])])
            order = np.argsort(d)[::-1]
            selected = corr_prune_topk(Xs, d, TOP_K, CORR_THR)
            sel_names = [names[j] for j in selected]
            sel_set = set(sel_names)

            for r, j in enumerate(order):
                rank_lists[names[j]][frac].append(r + 1)
                d_lists[names[j]][frac].append(float(d[j]))
            for j in selected:
                select_counts[names[j]][frac] += 1

            jac = len(ref_set & sel_set) / max(1, len(ref_set | sel_set))
            jaccard_rows.append({"fraction": frac, "repeat": rep, "jaccard_to_full": jac, "n_selected": len(sel_names)})

            # quick LogReg fit on subset, evaluate on held-out originals in this split's test side
            # Use complementary indices as test
            te = np.array([i for i in range(n) if i not in set(idx.tolist())], dtype=int)
            if len(te) >= 4 and len(np.unique(y[te])) == 2 and len(selected) >= 2:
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
                pipe.fit(Xs[:, selected], ys)
                pred = pipe.predict(X[te][:, selected])
                acc_rows.append(
                    {
                        "fraction": frac,
                        "repeat": rep,
                        "test_acc": float(accuracy_score(y[te], pred)),
                        "n_train": int(len(idx)),
                        "n_test": int(len(te)),
                    }
                )

        print(f"frac={frac:.2f} mean Jaccard to full-selected={pd.DataFrame(jaccard_rows).query('fraction==@frac')['jaccard_to_full'].mean():.3f}")

    # Build stability table
    rows = []
    for f in names:
        row = {
            "feature": f,
            "full_abs_d": ref["abs_d"][f],
            "full_rank": ref["rank"][f],
            "in_full_selected15": int(f in ref_set),
        }
        freqs = []
        for fr in FRACTIONS:
            freq = select_counts[f][fr] / N_REPEATS
            row[f"sel_freq_{int(fr*100)}"] = freq
            freqs.append(freq)
            ranks = rank_lists[f][fr]
            row[f"mean_rank_{int(fr*100)}"] = float(np.mean(ranks)) if ranks else np.nan
            row[f"std_rank_{int(fr*100)}"] = float(np.std(ranks)) if ranks else np.nan
            ds = d_lists[f][fr]
            row[f"mean_d_{int(fr*100)}"] = float(np.mean(ds)) if ds else np.nan
        row["mean_sel_freq"] = float(np.mean(freqs))
        row["min_sel_freq"] = float(np.min(freqs))
        row["freq_drop_90_to_50"] = float(row["sel_freq_90"] - row["sel_freq_50"])
        rows.append(row)

    stab = pd.DataFrame(rows).sort_values(["mean_sel_freq", "full_abs_d"], ascending=False)
    stab.to_csv(OUT / "feature_stability_by_subset.csv", index=False)

    jac = pd.DataFrame(jaccard_rows)
    jac_sum = (
        jac.groupby("fraction", as_index=False)
        .agg(jaccard_mean=("jaccard_to_full", "mean"), jaccard_std=("jaccard_to_full", "std"))
        .sort_values("fraction")
    )
    jac_sum.to_csv(OUT / "selection_jaccard_vs_fraction.csv", index=False)

    acc = pd.DataFrame(acc_rows)
    if len(acc):
        acc_sum = (
            acc.groupby("fraction", as_index=False)
            .agg(test_acc_mean=("test_acc", "mean"), test_acc_std=("test_acc", "std"), n=("test_acc", "count"))
            .sort_values("fraction")
        )
        acc_sum.to_csv(OUT / "subset_train_holdout_accuracy.csv", index=False)
    else:
        acc_sum = pd.DataFrame()

    # stable / unstable categories
    stable = stab[stab["min_sel_freq"] >= 0.60].copy()
    unstable = stab[(stab["in_full_selected15"] == 1) & (stab["min_sel_freq"] < 0.40)].copy()
    always_weak = stab[(stab["mean_sel_freq"] < 0.20) & (stab["in_full_selected15"] == 0)].copy()

    summary = {
        "n_episodes": int(n),
        "n_features": len(names),
        "fractions": FRACTIONS,
        "n_repeats": N_REPEATS,
        "top_k": TOP_K,
        "full_selected15": ref["selected_corr15"],
        "jaccard_vs_fraction": jac_sum.to_dict("records"),
        "holdout_acc_vs_fraction": acc_sum.to_dict("records") if len(acc_sum) else [],
        "stable_features_min_freq>=0.60": stable["feature"].tolist(),
        "unstable_among_full15_min_freq<0.40": unstable["feature"].tolist(),
        "rarely_selected": always_weak["feature"].tolist()[:15],
        "interpretation": [
            "If a feature stays selected across 50–90% subsets, it is less likely a full-data fluke.",
            "If Jaccard to the full-data shortlist collapses at smaller fractions, selection overfits the 48-sample set.",
            "Holdout accuracy from subset-trained models shows how much performance depends on seeing most episodes.",
        ],
    }
    (OUT / "subset_stability_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plots
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.errorbar(jac_sum["fraction"], jac_sum["jaccard_mean"], yerr=jac_sum["jaccard_std"], fmt="-o")
    ax.set_xlabel("subset fraction of episodes")
    ax.set_ylabel("Jaccard vs full-data selected-15")
    ax.set_ylim(0, 1.05)
    ax.set_title("Selected-feature stability vs data fraction")
    fig.tight_layout()
    fig.savefig(OUT / "plot_jaccard_vs_fraction.png", dpi=140)
    plt.close(fig)

    if len(acc_sum):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        ax.errorbar(acc_sum["fraction"], acc_sum["test_acc_mean"], yerr=acc_sum["test_acc_std"], fmt="-o", color="#e76f51")
        ax.set_xlabel("train subset fraction")
        ax.set_ylabel("holdout accuracy (remaining originals)")
        ax.set_ylim(0.4, 1.0)
        ax.set_title("Model generalization when trained on partial data")
        fig.tight_layout()
        fig.savefig(OUT / "plot_holdout_acc_vs_fraction.png", dpi=140)
        plt.close(fig)

    # top features frequency heatmap-like lines
    top_show = stab.head(20)["feature"].tolist()
    fig, ax = plt.subplots(figsize=(9, 5.5))
    xs = FRACTIONS
    for f in top_show:
        ys = [select_counts[f][fr] / N_REPEATS for fr in FRACTIONS]
        ax.plot(xs, ys, "-o", label=f, alpha=0.85)
    ax.set_xlabel("subset fraction")
    ax.set_ylabel("selection frequency (corr-prune top15)")
    ax.set_ylim(0, 1.05)
    ax.set_title("Top features: how often they survive on partial data")
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "plot_feature_sel_freq_curves.png", dpi=140)
    plt.close(fig)

    # bar: mean selection frequency for full-selected15
    fig, ax = plt.subplots(figsize=(9, 5))
    sub = stab[stab["in_full_selected15"] == 1].sort_values("mean_sel_freq")
    ax.barh(sub["feature"], sub["mean_sel_freq"], color="#2a9d8f")
    ax.axvline(0.6, color="gray", ls="--", lw=1)
    ax.set_xlabel("mean selection frequency across 50–90% subsets")
    ax.set_title("Full-data selected-15: stability on partial data")
    fig.tight_layout()
    fig.savefig(OUT / "plot_full15_stability_bars.png", dpi=140)
    plt.close(fig)

    md = [
        "# Subset feature stability (overfit check)",
        "",
        f"- Episodes={n}, repeats={N_REPEATS}, fractions={FRACTIONS}, select k={TOP_K} with corr≥{CORR_THR} prune",
        "",
        "## Jaccard of selected set vs full-data shortlist",
        "",
        jac_sum.to_string(index=False),
        "",
        "## Holdout accuracy when training on subset",
        "",
        (acc_sum.to_string(index=False) if len(acc_sum) else "(n/a)"),
        "",
        "## Stable features (min sel freq ≥ 0.60)",
        "",
        ", ".join(stable["feature"].tolist()) or "(none)",
        "",
        "## Unstable among full-data top15 (min freq < 0.40)",
        "",
        ", ".join(unstable["feature"].tolist()) or "(none)",
        "",
        "## Full stability table (head)",
        "",
        stab.head(25).to_string(index=False),
        "",
    ]
    (OUT / "subset_stability_report.md").write_text("\n".join(md), encoding="utf-8")

    print("\nJaccard vs fraction:")
    print(jac_sum.to_string(index=False))
    if len(acc_sum):
        print("\nHoldout acc vs fraction:")
        print(acc_sum.to_string(index=False))
    print("\nStable (min freq>=0.60):", stable["feature"].tolist())
    print("Unstable in full15:", unstable["feature"].tolist())
    print("\nTop mean-frequency features:")
    print(stab[["feature", "full_rank", "in_full_selected15", "mean_sel_freq", "sel_freq_50", "sel_freq_90"]].head(20).to_string(index=False))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
