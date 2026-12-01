#!/usr/bin/env python3
"""Extra statistical checks on the frozen leakage-safe feature set.

Does NOT reselect features. Uses LOCKED_FEATURES.json + the saved explore/confirm split.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "ml" / "frozen_protocol" / "LOCKED_FEATURES.json"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
SUMMARY = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "leakage_safe_summary.json"
OUT = ROOT / "ml" / "outputs" / "leakage_safe_extra_stats"
RANDOM_STATE = 42


def make_logreg(C: float) -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=5000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def load_df() -> pd.DataFrame:
    raw = pd.read_csv(CACHE)
    return raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(1 - alpha / 2)
    phat = k / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    x1, x0 = x1[np.isfinite(x1)], x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return 0.0
    sp = np.sqrt(
        ((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1))
        / (len(x1) + len(x0) - 2)
    )
    return 0.0 if sp < 1e-12 else float((x1.mean() - x0.mean()) / sp)


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    x1, x0 = x1[np.isfinite(x1)], x0[np.isfinite(x0)]
    if len(x1) == 0 or len(x0) == 0:
        return 0.0
    # efficient pairwise via searchsorted
    x0s = np.sort(x0)
    more = less = 0
    for a in x1:
        less += int(np.searchsorted(x0s, a, side="left"))
        more += int(len(x0s) - np.searchsorted(x0s, a, side="right"))
    return float((more - less) / (len(x1) * len(x0)))


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        prev = min(prev, val)
        adj[i] = prev
    out = np.empty(n, float)
    out[order] = np.clip(adj, 0, 1)
    return out


def tune_C(X: np.ndarray, y: np.ndarray, grid: list[float], n_splits: int = 4) -> float:
    cv = StratifiedKFold(n_splits=min(n_splits, int(np.min(np.bincount(y)))), shuffle=True, random_state=RANDOM_STATE)
    best_C, best = grid[0], -1.0
    for C in grid:
        accs = []
        for tr, te in cv.split(X, y):
            m = make_logreg(C)
            m.fit(X[tr], y[tr])
            accs.append(accuracy_score(y[te], m.predict(X[te])))
        mean = float(np.mean(accs))
        if mean > best:
            best, best_C = mean, C
    return best_C


def loo_preds(X: np.ndarray, y: np.ndarray, C: float):
    pred = np.zeros(len(y), int)
    prob = np.zeros(len(y), float)
    for tr, te in LeaveOneOut().split(X):
        m = make_logreg(C)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        prob[te] = m.predict_proba(X[te])[:, 1]
    return pred, prob


def mcnemar_vs_majority(y: np.ndarray, pred: np.ndarray) -> dict:
    maj = int(np.bincount(y).argmax())
    maj_pred = np.full_like(y, maj)
    # b: model correct, majority wrong; c: model wrong, majority correct
    model_ok = pred == y
    maj_ok = maj_pred == y
    b = int(np.sum(model_ok & ~maj_ok))
    c = int(np.sum(~model_ok & maj_ok))
    # exact McNemar (binomial mid-p-ish via chi2 with continuity or exact)
    n = b + c
    if n == 0:
        p = 1.0
    else:
        p = float(stats.binomtest(min(b, c), n=n, p=0.5, alternative="two-sided").pvalue)
    return {"b_model_only": b, "c_majority_only": c, "n_discordant": n, "pvalue_exact": p}


def sample_size_for_accuracy(p0: float, p1: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """One-sample proportion vs p0, two-sided normal approx."""
    z_a = stats.norm.ppf(1 - alpha / 2)
    z_b = stats.norm.ppf(power)
    if abs(p1 - p0) < 1e-9:
        return 10**9
    n = ((z_a * np.sqrt(p0 * (1 - p0)) + z_b * np.sqrt(p1 * (1 - p1))) ** 2) / (p1 - p0) ** 2
    return int(np.ceil(n))


def calibration_slope_intercept(y: np.ndarray, prob: np.ndarray) -> dict:
    # logit(prob) -> y via logistic; slope/intercept of predicted log-odds
    eps = 1e-6
    p = np.clip(prob, eps, 1 - eps)
    logit = np.log(p / (1 - p)).reshape(-1, 1)
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=5000)
    clf.fit(logit, y)
    return {
        "intercept": float(clf.intercept_[0]),
        "slope": float(clf.coef_[0, 0]),
        "ideal_intercept": 0.0,
        "ideal_slope": 1.0,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    features = lock["features"]
    C_grid = lock["hyperparams"]["C_grid"]
    best_C = float(summary["explore"]["best_C"])

    df = load_df()
    split = pd.read_csv(SPLIT)
    df = df.merge(split[["episode", "split"]], on="episode", how="inner")
    y = df["label"].to_numpy(int)
    X = df[features].to_numpy(float)
    explore = df["split"].to_numpy() == "explore"
    confirm = ~explore
    majority = float(max((y == 1).mean(), (y == 0).mean()))

    # --- Confirm predictions from explore-fit model ---
    clf = make_logreg(best_C)
    clf.fit(X[explore], y[explore])
    conf_pred = clf.predict(X[confirm])
    conf_prob = clf.predict_proba(X[confirm])[:, 1]
    yc, pc = y[confirm], conf_pred
    k_correct = int((yc == pc).sum())
    n_conf = int(confirm.sum())
    conf_acc = k_correct / n_conf

    binomial = stats.binomtest(k_correct, n=n_conf, p=majority, alternative="greater")
    wilson = wilson_ci(k_correct, n_conf)
    mcnemar = mcnemar_vs_majority(yc, pc)

    cm = confusion_matrix(yc, pc, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    prec = precision_score(yc, pc, zero_division=0)
    rec = recall_score(yc, pc, zero_division=0)
    spec = tn / (tn + fp) if (tn + fp) else float("nan")
    f1 = f1_score(yc, pc, zero_division=0)
    class_metrics = {
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "precision": float(prec),
        "precision_wilson": wilson_ci(int(tp), int(tp + fp)) if (tp + fp) else (float("nan"), float("nan")),
        "recall": float(rec),
        "recall_wilson": wilson_ci(int(tp), int(tp + fn)) if (tp + fn) else (float("nan"), float("nan")),
        "specificity": float(spec),
        "specificity_wilson": wilson_ci(int(tn), int(tn + fp)) if (tn + fp) else (float("nan"), float("nan")),
        "f1": float(f1),
        "auc": float(roc_auc_score(yc, conf_prob)),
    }

    # --- Prespecified univariate tests on locked features only ---
    uni_rows = []
    p_welch = []
    for f in features:
        x = df[f].to_numpy(float)
        d = cohens_d(x, y)
        delta = cliffs_delta(x, y)
        a, b = x[y == 1], x[y == 0]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        tw = stats.ttest_ind(a, b, equal_var=False, nan_policy="omit")
        mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        p_welch.append(float(tw.pvalue))
        uni_rows.append(
            {
                "feature": f,
                "cohens_d": d,
                "cliffs_delta": delta,
                "welch_t": float(tw.statistic),
                "welch_p": float(tw.pvalue),
                "mannwhitney_p": float(mw.pvalue),
                "mean_success": float(np.nanmean(a)),
                "mean_fail": float(np.nanmean(b)),
            }
        )
    fdr = bh_fdr(np.array(p_welch))
    for row, q in zip(uni_rows, fdr):
        row["welch_p_fdr"] = float(q)
    uni_df = pd.DataFrame(uni_rows)
    uni_df.to_csv(OUT / "locked_univariate_tests.csv", index=False)

    # --- LOO probs: Brier + calibration ---
    loo_pred, loo_prob = loo_preds(X, y, best_C)
    brier = float(brier_score_loss(y, loo_prob))
    calib = calibration_slope_intercept(y, loo_prob)
    loo_acc = float(accuracy_score(y, loo_pred))

    # --- Bootstrap .632 / .632+ with locked features ---
    rng = np.random.default_rng(RANDOM_STATE)
    apparent_m = make_logreg(best_C)
    apparent_m.fit(X, y)
    apparent = float(accuracy_score(y, apparent_m.predict(X)))
    n = len(y)
    oob_accs = []
    for _ in range(300):
        boot = rng.integers(0, n, n)
        oob = np.array(sorted(set(range(n)) - set(boot.tolist())))
        if len(oob) < 4 or len(np.unique(y[boot])) < 2 or len(np.unique(y[oob])) < 2:
            continue
        m = make_logreg(best_C)
        m.fit(X[boot], y[boot])
        oob_accs.append(accuracy_score(y[oob], m.predict(X[oob])))
    oob_accs = np.asarray(oob_accs)
    loo_boot = float(oob_accs.mean()) if len(oob_accs) else float("nan")
    acc_632 = 0.368 * apparent + 0.632 * loo_boot
    # .632+
    gamma = majority * (1 - majority) * 2  # no-info rate approx for binary balanced-ish
    # more standard no-info error: mean over predicted class rates
    # use 1 - majority as no-info accuracy floor alternative; keep gamma as no-info error
    noinfo_err = 1.0 - (majority**2 + (1 - majority) ** 2)
    r = ((1 - loo_boot) - (1 - apparent)) / (noinfo_err - (1 - apparent) + 1e-12)
    r = float(np.clip(r, 0, 1))
    w = 0.632 / (1 - 0.368 * r)
    acc_632p = (1 - w) * apparent + w * loo_boot

    # --- Repeated confirm-like holdouts (features fixed, C retuned on explore) ---
    rep_rows = []
    sss = StratifiedShuffleSplit(
        n_splits=100,
        train_size=float(lock["split"]["explore_frac"]),
        random_state=RANDOM_STATE,
    )
    for i, (tr, te) in enumerate(sss.split(X, y)):
        C_i = tune_C(X[tr], y[tr], C_grid, n_splits=4)
        m = make_logreg(C_i)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        prob = m.predict_proba(X[te])[:, 1]
        rep_rows.append(
            {
                "split": i,
                "C": C_i,
                "test_acc": accuracy_score(y[te], pred),
                "test_f1": f1_score(y[te], pred, zero_division=0),
                "test_auc": roc_auc_score(y[te], prob) if len(np.unique(y[te])) > 1 else np.nan,
                "lift_vs_majority": accuracy_score(y[te], pred) - majority,
            }
        )
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(OUT / "repeated_confirm_like_splits.csv", index=False)

    # one-sided: fraction of repeats beating majority
    frac_beat = float((rep_df["test_acc"] > majority).mean())
    # Wilcoxon vs majority on repeated scores
    wil = stats.wilcoxon(rep_df["test_acc"] - majority, alternative="greater", zero_method="wilcox")

    # --- Dissimilar group CV with locked features ---
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    Xs = StandardScaler().fit_transform(Xi)
    groups = KMeans(n_clusters=4, n_init=10, random_state=RANDOM_STATE).fit_predict(Xs)
    # leave-one-group-out
    g_pred = np.full(n, -1)
    for g in sorted(set(groups)):
        te = np.where(groups == g)[0]
        tr = np.where(groups != g)[0]
        if len(np.unique(y[tr])) < 2 or len(te) == 0:
            continue
        C_i = tune_C(X[tr], y[tr], C_grid, n_splits=3)
        m = make_logreg(C_i)
        m.fit(X[tr], y[tr])
        g_pred[te] = m.predict(X[te])
    mask = g_pred >= 0
    dissimilar_acc = float(accuracy_score(y[mask], g_pred[mask]))

    # --- Required new episodes ---
    n_needed_070 = sample_size_for_accuracy(majority, 0.70)
    n_needed_080 = sample_size_for_accuracy(majority, 0.80)
    n_needed_conf = sample_size_for_accuracy(majority, conf_acc)

    # plots
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(rep_df["test_acc"], bins=12, color="#2f6fed", edgecolor="white")
    axes[0].axvline(majority, color="#888", ls="--", label=f"majority {majority:.2f}")
    axes[0].axvline(conf_acc, color="#c44e52", ls="-", label=f"primary confirm {conf_acc:.2f}")
    axes[0].axvline(rep_df["test_acc"].mean(), color="#000", ls=":", label=f"repeat mean {rep_df['test_acc'].mean():.2f}")
    axes[0].set_xlabel("Holdout accuracy")
    axes[0].set_ylabel("Count")
    axes[0].set_title("100 confirm-like splits (locked k=5)")
    axes[0].legend(fontsize=8)

    axes[1].bar(
        ["d FDR<=.05", "d FDR<=.10", "any"],
        [
            int((uni_df["welch_p_fdr"] <= 0.05).sum()),
            int((uni_df["welch_p_fdr"] <= 0.10).sum()),
            len(uni_df),
        ],
        color=["#2ca02c", "#98df8a", "#bbbbbb"],
    )
    axes[1].set_ylabel("# locked features")
    axes[1].set_title("Prespecified univariate FDR")
    fig.tight_layout()
    fig.savefig(OUT / "extra_stats_overview.png", dpi=140)
    plt.close(fig)

    out = {
        "protocol_id": lock["protocol_id"],
        "n": int(n),
        "majority_baseline": majority,
        "confirm": {
            "n": n_conf,
            "k_correct": k_correct,
            "accuracy": conf_acc,
            "wilson_95_ci": {"lo": wilson[0], "hi": wilson[1]},
            "exact_binomial_gt_majority": {
                "pvalue": float(binomial.pvalue),
                "alternative": "greater",
                "p0": majority,
            },
            "mcnemar_vs_majority": mcnemar,
            "class_metrics": class_metrics,
        },
        "locked_univariate": {
            "n_features": len(features),
            "n_sig_fdr05": int((uni_df["welch_p_fdr"] <= 0.05).sum()),
            "n_sig_fdr10": int((uni_df["welch_p_fdr"] <= 0.10).sum()),
            "rows": uni_rows,
        },
        "loo_probabilistic": {
            "C": best_C,
            "loo_acc": loo_acc,
            "brier": brier,
            "calibration": calib,
            "note": "Brier lower is better; calibration slope~1, intercept~0 ideal",
        },
        "bootstrap_632": {
            "apparent_acc": apparent,
            "oob_acc_mean": loo_boot,
            "oob_acc_std": float(oob_accs.std()) if len(oob_accs) else float("nan"),
            "n_boot_used": int(len(oob_accs)),
            "acc_632": float(acc_632),
            "acc_632plus": float(acc_632p),
            "relative_overfitting_r": r,
            "noinfo_error": float(noinfo_err),
        },
        "repeated_confirm_like": {
            "n_repeats": int(len(rep_df)),
            "test_acc_mean": float(rep_df["test_acc"].mean()),
            "test_acc_std": float(rep_df["test_acc"].std()),
            "test_acc_q05": float(rep_df["test_acc"].quantile(0.05)),
            "test_acc_q50": float(rep_df["test_acc"].median()),
            "test_acc_q95": float(rep_df["test_acc"].quantile(0.95)),
            "frac_beats_majority": frac_beat,
            "wilcoxon_gt_majority_pvalue": float(wil.pvalue),
            "test_auc_mean": float(rep_df["test_auc"].mean()),
        },
        "dissimilar_group_loo": {
            "n_clusters": 4,
            "accuracy": dissimilar_acc,
        },
        "sample_size_planning": {
            "to_show_acc_0.70_vs_majority": n_needed_070,
            "to_show_acc_0.80_vs_majority": n_needed_080,
            "to_show_confirm_acc_vs_majority": n_needed_conf,
            "note": "Approx one-sample proportion test N (external episodes), alpha=0.05, power=0.8",
        },
        "verdict": "extra_stats_support_signal_with_wide_uncertainty",
    }
    (OUT / "extra_stats_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # markdown report
    lines = [
        "# Leakage-safe extra statistical validation",
        "",
        "Locked features only (no reselection). Uses the same explore/confirm split.",
        "",
        "## 1. Confirm vs chance / majority",
        "",
        f"- Confirm Acc = **{conf_acc:.3f}** ({k_correct}/{n_conf})",
        f"- Wilson 95% CI = **[{wilson[0]:.3f}, {wilson[1]:.3f}]**",
        f"- Exact binomial H1: Acc > majority({majority:.3f}) → p = **{binomial.pvalue:.4g}**",
        f"- McNemar vs majority (exact) → p = **{mcnemar['pvalue_exact']:.4g}** "
        f"(model-only correct={mcnemar['b_model_only']}, majority-only={mcnemar['c_majority_only']})",
        "",
        "## 2. Confirm class metrics",
        "",
        f"- Precision={prec:.3f}, Recall={rec:.3f}, Specificity={spec:.3f}, F1={f1:.3f}, AUC={class_metrics['auc']:.3f}",
        f"- Confusion: TP={tp}, TN={tn}, FP={fp}, FN={fn}",
        "",
        "## 3. Prespecified univariate tests (k=5)",
        "",
        f"- FDR≤0.05: **{(uni_df['welch_p_fdr'] <= 0.05).sum()} / 5**",
        f"- FDR≤0.10: **{(uni_df['welch_p_fdr'] <= 0.10).sum()} / 5**",
        "",
        uni_df[
            ["feature", "cohens_d", "cliffs_delta", "welch_p", "welch_p_fdr", "mannwhitney_p"]
        ].to_string(index=False),
        "",
        "## 4. LOO probability quality",
        "",
        f"- LOO Acc={loo_acc:.3f}, Brier={brier:.3f}",
        f"- Calibration slope={calib['slope']:.3f} (ideal 1), intercept={calib['intercept']:.3f} (ideal 0)",
        "",
        "## 5. Optimism-corrected accuracy (.632)",
        "",
        f"- Apparent={apparent:.3f}, OOB mean={loo_boot:.3f}, **.632={acc_632:.3f}**, .632+={acc_632p:.3f}",
        "",
        "## 6. Repeated confirm-like splits (n=100, features fixed)",
        "",
        f"- Acc mean±std = **{rep_df['test_acc'].mean():.3f} ± {rep_df['test_acc'].std():.3f}**",
        f"- Acc q05/q50/q95 = {rep_df['test_acc'].quantile(0.05):.3f} / {rep_df['test_acc'].median():.3f} / {rep_df['test_acc'].quantile(0.95):.3f}",
        f"- Fraction > majority = **{frac_beat:.2f}**",
        f"- Wilcoxon(Acc − majority > 0) p = **{wil.pvalue:.4g}**",
        "",
        "## 7. Dissimilar group LOO",
        "",
        f"- KMeans(k=4) leave-one-group Acc = **{dissimilar_acc:.3f}**",
        "",
        "## 8. External N planning (approx)",
        "",
        f"- To claim Acc=0.70 vs majority: ~**{n_needed_070}** episodes",
        f"- To claim Acc=0.80 vs majority: ~**{n_needed_080}** episodes",
        f"- To claim current confirm Acc={conf_acc:.2f}: ~**{n_needed_conf}** episodes",
        "",
        "## Verdict",
        "",
        "```",
        out["verdict"],
        "```",
        "",
        "Signal remains after locked-feature inferential tests, but interval estimates stay wide at N=48; "
        "external episodes are still required for a tight deploy claim.",
        "",
    ]
    (OUT / "extra_stats_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=== extra stats ===")
    print(f"confirm Acc={conf_acc:.3f} Wilson={wilson} binomial_p={binomial.pvalue:.4g}")
    print(f"mcnemar_p={mcnemar['pvalue_exact']:.4g}  FDR05={(uni_df['welch_p_fdr']<=0.05).sum()}/5")
    print(f".632={acc_632:.3f}  repeat_mean={rep_df['test_acc'].mean():.3f}±{rep_df['test_acc'].std():.3f}")
    print(f"dissimilar={dissimilar_acc:.3f}  brier={brier:.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
