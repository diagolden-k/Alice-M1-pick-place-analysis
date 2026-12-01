"""Sweep Train:Val:Test ratios on subset-stable features."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "outputs" / "tvt_ratio_sweep"
OUT.mkdir(parents=True, exist_ok=True)

FEAT_JSON = ROOT / "ml" / "outputs" / "stable_features_tvt" / "stable_feature_list.json"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
RANDOM_STATE = 42
N_SPLITS = 40

# (train, val, test) — must sum to 1.0
RATIOS = [
    (0.50, 0.25, 0.25),
    (0.60, 0.20, 0.20),  # previous default
    (0.70, 0.15, 0.15),
    (0.70, 0.10, 0.20),
    (0.80, 0.10, 0.10),
    (0.34, 0.33, 0.33),  # nearly equal
]


def make_pipe(model: str, C: float = 0.3):
    if model == "logreg":
        clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE)
    elif model == "svm_linear":
        clf = SVC(C=C, kernel="linear", class_weight="balanced", random_state=RANDOM_STATE)
    else:
        clf = SVC(C=C, gamma="scale", kernel="rbf", class_weight="balanced", random_state=RANDOM_STATE)
    return Pipeline(
        [("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler()), ("clf", clf)]
    )


def stratified_tvt(y: np.ndarray, train_f: float, val_f: float, test_f: float, seed: int):
    n = len(y)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=test_f, random_state=seed)
    trainval_idx, test_idx = next(sss1.split(np.zeros(n), y))
    val_ratio_in_tv = val_f / (train_f + val_f)
    y_tv = y[trainval_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio_in_tv, random_state=seed + 17)
    tr_l, va_l = next(sss2.split(np.zeros(len(trainval_idx)), y_tv))
    return trainval_idx[tr_l], trainval_idx[va_l], test_idx


def tune_eval(X, y, tr, va, te, model: str):
    Xtr, ytr = X[tr], y[tr]
    Xva, yva = X[va], y[va]
    Xte, yte = X[te], y[te]
    best_C, best_val = 0.3, -1.0
    for C in [0.1, 0.3, 1.0, 3.0, 10.0]:
        pipe = make_pipe(model, C=C)
        pipe.fit(Xtr, ytr)
        acc = accuracy_score(yva, pipe.predict(Xva))
        if acc > best_val:
            best_val, best_C = acc, C
    pipe = make_pipe(model, C=best_C)
    pipe.fit(Xtr, ytr)
    return {
        "best_C": best_C,
        "n_train": int(len(tr)),
        "n_val": int(len(va)),
        "n_test": int(len(te)),
        "train_acc": float(accuracy_score(ytr, pipe.predict(Xtr))),
        "val_acc": float(accuracy_score(yva, pipe.predict(Xva))),
        "test_acc": float(accuracy_score(yte, pipe.predict(Xte))),
        "test_f1": float(f1_score(yte, pipe.predict(Xte))) if len(np.unique(yte)) > 1 else np.nan,
    }


def main():
    feat_cols = json.loads(FEAT_JSON.read_text())["features"]
    raw = pd.read_csv(CACHE)
    df = raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    X = df[feat_cols].to_numpy(float)
    y = df["label"].to_numpy(int)
    print(f"n={len(y)} features={len(feat_cols)} splits={N_SPLITS}")

    rows = []
    models = ["logreg", "svm_linear", "svm_rbf"]
    for train_f, val_f, test_f in RATIOS:
        assert abs(train_f + val_f + test_f - 1.0) < 1e-9
        label = f"{int(round(train_f*100))}:{int(round(val_f*100))}:{int(round(test_f*100))}"
        for model in models:
            ok = 0
            for s in range(N_SPLITS):
                seed = RANDOM_STATE + s * 13
                tr, va, te = stratified_tvt(y, train_f, val_f, test_f, seed)
                if min(len(np.unique(y[tr])), len(np.unique(y[va])), len(np.unique(y[te]))) < 2:
                    continue
                # skip pathological tiny folds
                if len(tr) < 8 or len(va) < 3 or len(te) < 3:
                    continue
                r = tune_eval(X, y, tr, va, te, model)
                rows.append(
                    {
                        "ratio": label,
                        "train_frac": train_f,
                        "val_frac": val_f,
                        "test_frac": test_f,
                        "model": model,
                        "split_id": s,
                        **r,
                        "gap_train_test": r["train_acc"] - r["test_acc"],
                        "gap_val_test": r["val_acc"] - r["test_acc"],
                    }
                )
                ok += 1
            sub = [row for row in rows if row["ratio"] == label and row["model"] == model]
            accs = [row["test_acc"] for row in sub]
            print(
                f"{label:12s} {model:11s} test={np.mean(accs):.3f}±{np.std(accs):.3f} "
                f"n_train≈{np.mean([row['n_train'] for row in sub]):.0f} "
                f"n_val≈{np.mean([row['n_val'] for row in sub]):.0f} "
                f"n_test≈{np.mean([row['n_test'] for row in sub]):.0f} ok={ok}"
            )

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "tvt_ratio_raw.csv", index=False)

    summary = (
        res.groupby(["ratio", "model"], as_index=False)
        .agg(
            train_frac=("train_frac", "first"),
            val_frac=("val_frac", "first"),
            test_frac=("test_frac", "first"),
            n_train_mean=("n_train", "mean"),
            n_val_mean=("n_val", "mean"),
            n_test_mean=("n_test", "mean"),
            train_acc_mean=("train_acc", "mean"),
            val_acc_mean=("val_acc", "mean"),
            test_acc_mean=("test_acc", "mean"),
            test_acc_std=("test_acc", "std"),
            test_acc_median=("test_acc", "median"),
            test_f1_mean=("test_f1", "mean"),
            gap_train_test_mean=("gap_train_test", "mean"),
            gap_val_test_mean=("gap_val_test", "mean"),
            n=("test_acc", "count"),
        )
        .sort_values(["model", "train_frac", "test_frac"])
    )
    summary.to_csv(OUT / "tvt_ratio_summary.csv", index=False)

    # focus logreg table sorted by test mean
    log = summary[summary["model"] == "logreg"].sort_values("test_acc_mean", ascending=False)
    log.to_csv(OUT / "tvt_ratio_logreg_ranked.csv", index=False)

    out_json = {
        "features": feat_cols,
        "n_splits": N_SPLITS,
        "ratios": [{"train": a, "val": b, "test": c} for a, b, c in RATIOS],
        "logreg_ranked": log.to_dict("records"),
        "all_summary": summary.to_dict("records"),
    }
    (OUT / "tvt_ratio_summary.json").write_text(json.dumps(out_json, indent=2), encoding="utf-8")

    # plots
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2), sharey=True)
    for ax, model in zip(axes, models):
        sub = summary[summary["model"] == model].sort_values("train_frac")
        # order by ratio label as in RATIOS
        order = [f"{int(round(a*100))}:{int(round(b*100))}:{int(round(c*100))}" for a, b, c in RATIOS]
        sub = sub.set_index("ratio").reindex(order)
        x = np.arange(len(order))
        ax.errorbar(x, sub["test_acc_mean"], yerr=sub["test_acc_std"], fmt="-o", label="test")
        ax.plot(x, sub["val_acc_mean"], "--s", label="val", alpha=0.8)
        ax.plot(x, sub["train_acc_mean"], ":^", label="train", alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(order, rotation=30, ha="right")
        ax.set_title(model)
        ax.set_ylim(0.55, 1.02)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("accuracy")
    fig.suptitle("Stable-9 features: effect of Train:Val:Test ratio")
    fig.tight_layout()
    fig.savefig(OUT / "plot_tvt_ratio_curves.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    order = [f"{int(round(a*100))}:{int(round(b*100))}:{int(round(c*100))}" for a, b, c in RATIOS]
    sub = summary[summary["model"] == "logreg"].set_index("ratio").reindex(order)
    x = np.arange(len(order))
    w = 0.25
    ax.bar(x - w, sub["train_acc_mean"], w, label="train")
    ax.bar(x, sub["val_acc_mean"], w, label="val")
    ax.bar(x + w, sub["test_acc_mean"], w, label="test", yerr=sub["test_acc_std"], capsize=3)
    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=20, ha="right")
    ax.set_ylabel("LogReg accuracy")
    ax.set_ylim(0.55, 1.02)
    ax.legend()
    ax.set_title("LogReg Train/Val/Test vs split ratio")
    fig.tight_layout()
    fig.savefig(OUT / "plot_tvt_ratio_logreg_bars.png", dpi=140)
    plt.close(fig)

    md = [
        "# Train:Val:Test ratio sweep (stable 9 features)",
        "",
        f"- Features: {len(feat_cols)} subset-stable",
        f"- Repeats: {N_SPLITS}",
        "",
        "## LogReg ranked by test accuracy",
        "",
        log.to_string(index=False),
        "",
        "## All models",
        "",
        summary.to_string(index=False),
        "",
    ]
    (OUT / "tvt_ratio_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\nLogReg ranked:")
    print(log[["ratio", "n_train_mean", "n_val_mean", "n_test_mean", "test_acc_mean", "test_acc_std", "gap_train_test_mean"]].to_string(index=False))
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
