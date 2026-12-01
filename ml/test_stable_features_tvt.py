"""Train / Validation / Test evaluation using only subset-stable features.

Uses features that keep being selected when episodes are downsampled
(min selection frequency >= 0.60 across 50–90% subsets). Then evaluates
with stratified Train:Val:Test splits (never tune on test).
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "outputs" / "stable_features_tvt"
OUT.mkdir(parents=True, exist_ok=True)

STAB_CSV = ROOT / "ml" / "outputs" / "subset_feature_stability" / "feature_stability_by_subset.csv"
STAB_SUM = ROOT / "ml" / "outputs" / "subset_feature_stability" / "subset_stability_summary.json"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
EP = ROOT / "viz" / "outputs" / "episode_phase_features.csv"
RANDOM_STATE = 42

# Split ratios (of all 48 originals)
TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
TEST_FRAC = 0.20
N_SPLITS = 40
MIN_SEL_FREQ = 0.60


def make_pipe(model: str, C: float = 0.3):
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE)
    elif model == "svm_rbf":
        clf = SVC(C=C, gamma="scale", kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)
    elif model == "svm_linear":
        clf = SVC(C=C, kernel="linear", class_weight="balanced", random_state=RANDOM_STATE)
    elif model == "knn":
        clf = KNeighborsClassifier(n_neighbors=5, weights="distance")
    else:
        raise ValueError(model)
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", clf),
        ]
    )


def load_xy(feat_cols: list[str]):
    if CACHE.exists():
        raw = pd.read_csv(CACHE)
        df = raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    else:
        df = pd.read_csv(EP)
    missing = [c for c in feat_cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"Missing features: {missing}")
    X = df[feat_cols].to_numpy(float)
    y = df["label"].to_numpy(int)
    episodes = df["episode"].to_numpy(int)
    return df, X, y, episodes


def stratified_tvt_indices(y: np.ndarray, seed: int):
    """Return train/val/test index arrays with approx 60/20/20 stratified."""
    n = len(y)
    # first carve out test
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=TEST_FRAC, random_state=seed)
    trainval_idx, test_idx = next(sss1.split(np.zeros(n), y))
    # then split trainval into train and val (val = 0.20/0.80 of trainval = 0.25)
    y_tv = y[trainval_idx]
    val_ratio_in_tv = VAL_FRAC / (TRAIN_FRAC + VAL_FRAC)
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio_in_tv, random_state=seed + 17)
    tr_l, va_l = next(sss2.split(np.zeros(len(trainval_idx)), y_tv))
    train_idx = trainval_idx[tr_l]
    val_idx = trainval_idx[va_l]
    return train_idx, val_idx, test_idx


def tune_and_eval(X, y, train_idx, val_idx, test_idx, model: str):
    Xtr, ytr = X[train_idx], y[train_idx]
    Xva, yva = X[val_idx], y[val_idx]
    Xte, yte = X[test_idx], y[test_idx]

    if model == "knn":
        pipe = make_pipe(model)
        pipe.fit(Xtr, ytr)
        best_C = None
    else:
        grid = [0.1, 0.3, 1.0, 3.0, 10.0]
        best_C, best_val = None, -1.0
        for C in grid:
            pipe = make_pipe(model, C=C)
            pipe.fit(Xtr, ytr)
            acc = accuracy_score(yva, pipe.predict(Xva))
            if acc > best_val:
                best_val, best_C = acc, C
        pipe = make_pipe(model, C=best_C)
        pipe.fit(Xtr, ytr)

    pred_tr = pipe.predict(Xtr)
    pred_va = pipe.predict(Xva)
    pred_te = pipe.predict(Xte)
    return {
        "best_C": best_C,
        "train_acc": float(accuracy_score(ytr, pred_tr)),
        "val_acc": float(accuracy_score(yva, pred_va)),
        "test_acc": float(accuracy_score(yte, pred_te)),
        "train_f1": float(f1_score(ytr, pred_tr)) if len(np.unique(ytr)) > 1 else np.nan,
        "val_f1": float(f1_score(yva, pred_va)) if len(np.unique(yva)) > 1 else np.nan,
        "test_f1": float(f1_score(yte, pred_te)) if len(np.unique(yte)) > 1 else np.nan,
        "n_train": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "test_pred": pred_te,
        "test_true": yte,
        "test_idx": test_idx,
    }


def main():
    stab = pd.read_csv(STAB_CSV)
    stable = stab[stab["min_sel_freq"] >= MIN_SEL_FREQ].sort_values(
        ["mean_sel_freq", "full_abs_d"], ascending=False
    )
    feat_cols = stable["feature"].tolist()
    if not feat_cols:
        # fallback: use summary list
        feat_cols = json.loads(STAB_SUM.read_text())["stable_features_min_freq>=0.60"]

    print(f"Stable features (min_sel_freq>={MIN_SEL_FREQ}): {len(feat_cols)}")
    for f in feat_cols:
        print(f"  - {f}")

    df, X, y, episodes = load_xy(feat_cols)
    (OUT / "stable_feature_list.json").write_text(
        json.dumps(
            {
                "min_sel_freq": MIN_SEL_FREQ,
                "n_features": len(feat_cols),
                "features": feat_cols,
                "feature_stats": stable[
                    ["feature", "full_abs_d", "full_rank", "mean_sel_freq", "min_sel_freq"]
                ].to_dict("records"),
                "split": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
                "n_splits": N_SPLITS,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    models = ["logreg", "svm_linear", "svm_rbf", "knn"]
    rows = []
    # also one canonical split for detailed report
    canon_seed = RANDOM_STATE
    canon = {}

    for model in models:
        test_accs = []
        for s in range(N_SPLITS):
            seed = RANDOM_STATE + s * 13
            tr, va, te = stratified_tvt_indices(y, seed)
            # require both classes in each split
            if min(len(np.unique(y[tr])), len(np.unique(y[va])), len(np.unique(y[te]))) < 2:
                continue
            # require minimum sizes
            if len(te) < 6 or len(va) < 6 or len(tr) < 12:
                continue
            r = tune_and_eval(X, y, tr, va, te, model)
            rows.append(
                {
                    "model": model,
                    "split_id": s,
                    "best_C": r["best_C"],
                    "n_train": r["n_train"],
                    "n_val": r["n_val"],
                    "n_test": r["n_test"],
                    "train_acc": r["train_acc"],
                    "val_acc": r["val_acc"],
                    "test_acc": r["test_acc"],
                    "train_f1": r["train_f1"],
                    "val_f1": r["val_f1"],
                    "test_f1": r["test_f1"],
                    "gap_train_test": r["train_acc"] - r["test_acc"],
                    "gap_val_test": r["val_acc"] - r["test_acc"],
                }
            )
            test_accs.append(r["test_acc"])
            if model == "logreg" and s == 0:
                canon = {
                    "seed": seed,
                    "train_episodes": episodes[tr].tolist(),
                    "val_episodes": episodes[va].tolist(),
                    "test_episodes": episodes[te].tolist(),
                    "metrics": {k: v for k, v in r.items() if k not in ("test_pred", "test_true", "test_idx")},
                    "confusion_test": confusion_matrix(r["test_true"], r["test_pred"]).tolist(),
                }
        print(
            f"{model:11s} test_acc mean={np.mean(test_accs):.3f}±{np.std(test_accs):.3f} "
            f"(n_ok={len(test_accs)})"
        )

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "tvt_split_results.csv", index=False)

    summary_tbl = (
        res.groupby("model", as_index=False)
        .agg(
            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            test_acc_median=("test_acc", "median"),
            val_acc_mean=("val_acc", "mean"),
            train_acc_mean=("train_acc", "mean"),
            gap_train_test_mean=("gap_train_test", "mean"),
            gap_val_test_mean=("gap_val_test", "mean"),
            test_f1_mean=("test_f1", "mean"),
            n=("test_acc", "count"),
        )
        .sort_values("test_acc_mean", ascending=False)
    )
    summary_tbl.to_csv(OUT / "tvt_summary_by_model.csv", index=False)

    # Baseline comparison: same TVT protocol with pool40 all / physics17 if available
    baselines = {}
    try:
        pools = json.loads((ROOT / "ml/outputs/expanded_physics_pool/pool_definitions.json").read_text())
        for tag, cols in [("stable_only", feat_cols), ("physics17", pools["pool17"]), ("pool40", pools["pool40"])]:
            _, Xb, yb, _ = load_xy(cols)
            accs = []
            for s in range(N_SPLITS):
                seed = RANDOM_STATE + s * 13
                tr, va, te = stratified_tvt_indices(yb, seed)
                if min(len(np.unique(yb[tr])), len(np.unique(yb[va])), len(np.unique(yb[te]))) < 2:
                    continue
                r = tune_and_eval(Xb, yb, tr, va, te, "logreg")
                accs.append(r["test_acc"])
            baselines[tag] = {
                "n_features": len(cols),
                "test_acc_mean": float(np.mean(accs)),
                "test_acc_std": float(np.std(accs)),
                "features": cols if tag == "stable_only" else cols,
            }
            print(f"baseline logreg {tag:12s} n={len(cols):2d} test={np.mean(accs):.3f}±{np.std(accs):.3f}")
    except Exception as e:
        print("baseline compare skipped:", e)

    (OUT / "canonical_split_logreg.json").write_text(json.dumps(canon, indent=2), encoding="utf-8")
    summary = {
        "stable_features": feat_cols,
        "split_ratio": {"train": TRAIN_FRAC, "val": VAL_FRAC, "test": TEST_FRAC},
        "n_splits": N_SPLITS,
        "by_model": summary_tbl.to_dict("records"),
        "baselines_logreg": baselines,
        "protocol": [
            "Features fixed a priori from subset-stability filter (no reselection on TVT splits).",
            "Stratified Train:Val:Test = 60:20:20.",
            "Hyperparameter C chosen on Validation only; Test scored once per split.",
            "Repeated over many seeds because n=48 makes a single split noisy.",
        ],
    }
    (OUT / "tvt_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # plots
    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = summary_tbl["model"].tolist()
    data = [res.loc[res["model"] == m, "test_acc"].to_numpy() for m in order]
    ax.boxplot(data, tick_labels=order, showmeans=True)
    ax.set_ylabel("Test accuracy")
    ax.set_title("Train/Val/Test (60/20/20) on subset-stable features")
    ax.set_ylim(0.4, 1.05)
    fig.tight_layout()
    fig.savefig(OUT / "plot_tvt_test_acc_boxplot.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = np.arange(len(summary_tbl))
    w = 0.25
    ax.bar(x - w, summary_tbl["train_acc_mean"], w, label="train")
    ax.bar(x, summary_tbl["val_acc_mean"], w, label="val")
    ax.bar(x + w, summary_tbl["test_acc_mean"], w, label="test")
    ax.set_xticks(x)
    ax.set_xticklabels(summary_tbl["model"])
    ax.set_ylabel("mean accuracy")
    ax.set_ylim(0.5, 1.05)
    ax.legend()
    ax.set_title("Mean Train / Val / Test accuracy")
    fig.tight_layout()
    fig.savefig(OUT / "plot_tvt_mean_bars.png", dpi=140)
    plt.close(fig)

    if baselines:
        fig, ax = plt.subplots(figsize=(7, 4))
        tags = list(baselines.keys())
        means = [baselines[t]["test_acc_mean"] for t in tags]
        stds = [baselines[t]["test_acc_std"] for t in tags]
        ns = [baselines[t]["n_features"] for t in tags]
        ax.bar(range(len(tags)), means, yerr=stds, color=["#2a9d8f", "#264653", "#e9c46a"])
        ax.set_xticks(range(len(tags)))
        ax.set_xticklabels([f"{t}\n(n={n})" for t, n in zip(tags, ns)])
        ax.set_ylabel("LogReg test accuracy")
        ax.set_ylim(0.5, 1.0)
        ax.set_title("Stable-only vs physics17 vs pool40 (same TVT protocol)")
        fig.tight_layout()
        fig.savefig(OUT / "plot_tvt_baseline_compare.png", dpi=140)
        plt.close(fig)

    md = [
        "# Stable-feature Train/Val/Test validation",
        "",
        f"- Stable features (min subset sel freq ≥ {MIN_SEL_FREQ}): **{len(feat_cols)}**",
        f"- Split: Train {TRAIN_FRAC:.0%} / Val {VAL_FRAC:.0%} / Test {TEST_FRAC:.0%}, repeats={N_SPLITS}",
        "",
        "## Features",
        "",
        "\n".join(f"- `{f}`" for f in feat_cols),
        "",
        "## Results by model",
        "",
        summary_tbl.to_string(index=False),
        "",
        "## LogReg feature-set comparison",
        "",
        json.dumps(baselines, indent=2),
        "",
    ]
    (OUT / "tvt_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\nSummary:")
    print(summary_tbl.to_string(index=False))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
