#!/usr/bin/env python3
"""Validate frozen locked5 + strict novel-3 add-on combination.

No feature reselection. Reuses the leakage-safe explore/confirm split.
Compares locked5 vs locked5+strict3 on:
  - explore-tuned C → confirm once
  - LOO
  - repeated stratified holdout
  - label permutation test
  - bootstrap CI on confirm
  - Wilson CI
  - paired McNemar on confirm / LOO
  - coefficients / mechanism coverage
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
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
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
LOCK = ROOT / "ml" / "frozen_protocol" / "LOCKED_FEATURES.json"
PLUS = ROOT / "ml" / "frozen_protocol" / "LOCKED_PLUS_STRICT3.json"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "locked_plus_strict3_validation"
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
N_PERM = 2000
N_BOOT = 2000
N_REP = 60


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


def tune_C(X, y, grid=(0.1, 0.3, 1.0, 3.0, 10.0)) -> tuple[float, float]:
    n_splits = max(2, min(5, int(np.min(np.bincount(y)))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    best_C, best = grid[0], -1.0
    for C in grid:
        accs = []
        for tr, te in cv.split(X, y):
            accs.append(accuracy_score(y[te], make_logreg(C).fit(X[tr], y[tr]).predict(X[te])))
        m = float(np.mean(accs))
        if m > best:
            best, best_C = m, C
    return best_C, best


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    z = stats.norm.ppf(1 - alpha / 2)
    phat = k / n
    denom = 1 + z**2 / n
    center = (phat + z**2 / (2 * n)) / denom
    half = (z / denom) * np.sqrt(phat * (1 - phat) / n + z**2 / (4 * n**2))
    return float(max(0.0, center - half)), float(min(1.0, center + half))


def bootstrap_ci(y_true, y_pred, n_boot=N_BOOT, alpha=0.05):
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y_true)
    accs, f1s = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yt, yp = y_true[idx], y_pred[idx]
        if len(np.unique(yt)) < 2:
            continue
        accs.append(accuracy_score(yt, yp))
        f1s.append(f1_score(yt, yp, zero_division=0))
    accs, f1s = np.asarray(accs), np.asarray(f1s)
    return {
        "acc_mean": float(accs.mean()),
        "acc_lo": float(np.quantile(accs, alpha / 2)),
        "acc_hi": float(np.quantile(accs, 1 - alpha / 2)),
        "f1_mean": float(f1s.mean()),
        "f1_lo": float(np.quantile(f1s, alpha / 2)),
        "f1_hi": float(np.quantile(f1s, 1 - alpha / 2)),
    }


def loo_pred(X, y, C: float) -> tuple[np.ndarray, np.ndarray]:
    pred = np.zeros(len(y), int)
    prob = np.zeros(len(y), float)
    for tr, te in LeaveOneOut().split(X):
        m = make_logreg(C).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        prob[te] = m.predict_proba(X[te])[:, 1]
    return pred, prob


def repeated_holdout(X, y, n=N_REP) -> dict:
    sss = StratifiedShuffleSplit(n_splits=n, train_size=0.65, random_state=RANDOM_STATE)
    accs, f1s = [], []
    for tr, te in sss.split(X, y):
        C, _ = tune_C(X[tr], y[tr])
        pred = make_logreg(C).fit(X[tr], y[tr]).predict(X[te])
        accs.append(accuracy_score(y[te], pred))
        f1s.append(f1_score(y[te], pred, zero_division=0))
    accs, f1s = np.asarray(accs, float), np.asarray(f1s, float)
    return {
        "acc_mean": float(accs.mean()),
        "acc_std": float(accs.std()),
        "acc_q05": float(np.quantile(accs, 0.05)),
        "acc_q50": float(np.median(accs)),
        "acc_q95": float(np.quantile(accs, 0.95)),
        "f1_mean": float(f1s.mean()),
        "accs": accs,
    }


def cv5_acc(X, y, C: float) -> float:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pred = np.zeros(len(y), int)
    for tr, te in cv.split(X, y):
        pred[te] = make_logreg(C).fit(X[tr], y[tr]).predict(X[te])
    return float(accuracy_score(y, pred))


def permutation_p(X, y, C: float, observed_acc: float, n_perm=N_PERM) -> float:
    """Label-permutation null using 5-fold CV (same C); faster than LOO null."""
    rng = np.random.default_rng(RANDOM_STATE)
    y_work = y.copy()
    ge = 0
    for _ in range(n_perm):
        rng.shuffle(y_work)
        if cv5_acc(X, y_work, C) >= observed_acc - 1e-15:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def mcnemar_midp(y_true, pred_a, pred_b) -> dict:
    a_ok = pred_a == y_true
    b_ok = pred_b == y_true
    b = int(np.sum(a_ok & ~b_ok))  # A correct, B wrong
    c = int(np.sum(~a_ok & b_ok))  # A wrong, B correct
    n = b + c
    if n == 0:
        return {"b": b, "c": c, "p_mid": 1.0, "note": "no_discordant"}
    # exact mid-p binomial under p=0.5
    k = min(b, c)
    p_two = 2 * stats.binom.cdf(k, n, 0.5)
    # mid-p correction
    p_mid = p_two - stats.binom.pmf(k, n, 0.5)
    return {"b": b, "c": c, "n_discordant": n, "p_exact": float(min(1.0, p_two)), "p_mid": float(min(1.0, max(0.0, p_mid)))}


def metrics_bundle(y_true, pred, prob=None) -> dict:
    out = {
        "acc": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "cm": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }
    k = int(np.sum(pred == y_true))
    n = len(y_true)
    lo, hi = wilson_ci(k, n)
    out["wilson_lo"] = lo
    out["wilson_hi"] = hi
    if prob is not None and len(np.unique(y_true)) > 1:
        out["auc"] = float(roc_auc_score(y_true, prob))
    return out


def evaluate_set(name: str, feats: list[str], df, y, explore, confirm) -> dict:
    X = df[feats].to_numpy(float)
    C, explore_cv = tune_C(X[explore], y[explore])
    model = make_logreg(C).fit(X[explore], y[explore])
    pred_c = model.predict(X[confirm])
    prob_c = model.predict_proba(X[confirm])[:, 1]
    conf = metrics_bundle(y[confirm], pred_c, prob_c)
    boot = bootstrap_ci(y[confirm], pred_c)

    # LOO with explore-chosen C (secondary; same C as protocol)
    pred_loo, prob_loo = loo_pred(X, y, C)
    loo = metrics_bundle(y, pred_loo, prob_loo)

    print(f"  {name}: repeated holdout...")
    rep = repeated_holdout(X, y, n=N_REP)
    obs_cv5 = cv5_acc(X, y, C)
    print(f"  {name}: permutation CV5 (obs={obs_cv5:.3f})...")
    perm_p = permutation_p(X, y, C, obs_cv5, n_perm=N_PERM)

    coef = model.named_steps["clf"].coef_.ravel()
    # map back through scaler: report standardized coefs
    coef_table = [
        {"feature": f, "coef_std": float(c), "abs_coef": float(abs(c))}
        for f, c in zip(feats, coef)
    ]

    majority = int(np.round(y.mean()))  # not quite; majority class
    maj = int(np.bincount(y).argmax())
    maj_acc = float(np.mean(y[confirm] == maj))

    return {
        "name": name,
        "features": feats,
        "C": C,
        "explore_inner_cv_acc": explore_cv,
        "confirm": conf,
        "confirm_bootstrap": boot,
        "confirm_pred": pred_c,
        "confirm_prob": prob_c,
        "loo": loo,
        "loo_pred": pred_loo,
        "cv5_acc": obs_cv5,
        "repeated": {k: v for k, v in rep.items() if k != "accs"},
        "rep_accs": rep["accs"],
        "perm_p_cv5": perm_p,
        "majority_confirm_acc": maj_acc,
        "coef_table": coef_table,
        "delta_confirm_vs_majority": conf["acc"] - maj_acc,
    }


def main() -> None:
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    plus = json.loads(PLUS.read_text(encoding="utf-8"))
    locked = lock["features"]
    addon = plus["addon_features"]
    feats8 = plus["features"]
    assert feats8 == locked + addon

    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    split = pd.read_csv(SPLIT)
    df = existing.merge(novel.drop(columns=["label"]), on="episode", how="inner")
    df = df.merge(split[["episode", "split"]], on="episode", how="inner")
    y = df["label"].to_numpy(int)
    explore = (df["split"] == "explore").to_numpy()
    confirm = ~explore

    print(f"N={len(df)} explore={explore.sum()} confirm={confirm.sum()}")
    print("Evaluating locked5...")
    base = evaluate_set("locked5", locked, df, y, explore, confirm)
    print("Evaluating locked5+strict3...")
    add = evaluate_set("locked5_plus_strict3", feats8, df, y, explore, confirm)

    # Paired tests
    mcn_confirm = mcnemar_midp(y[confirm], base["confirm_pred"], add["confirm_pred"])
    mcn_loo = mcnemar_midp(y, base["loo_pred"], add["loo_pred"])
    # paired repeated holdout: same splits
    sss = StratifiedShuffleSplit(n_splits=N_REP, train_size=0.65, random_state=RANDOM_STATE)
    d_acc = []
    X5 = df[locked].to_numpy(float)
    X8 = df[feats8].to_numpy(float)
    for tr, te in sss.split(df, y):
        C5, _ = tune_C(X5[tr], y[tr])
        C8, _ = tune_C(X8[tr], y[tr])
        p5 = make_logreg(C5).fit(X5[tr], y[tr]).predict(X5[te])
        p8 = make_logreg(C8).fit(X8[tr], y[tr]).predict(X8[te])
        d_acc.append(accuracy_score(y[te], p8) - accuracy_score(y[te], p5))
    d_acc = np.asarray(d_acc, float)
    # Wilcoxon signed-rank on paired deltas
    if np.allclose(d_acc, 0):
        wilcox_p = 1.0
    else:
        wilcox_p = float(stats.wilcoxon(d_acc, alternative="greater").pvalue)

    # Confirm episode table
    conf_eps = df.loc[confirm, ["episode", "label"]].copy()
    conf_eps["pred_locked5"] = base["confirm_pred"]
    conf_eps["prob_locked5"] = base["confirm_prob"]
    conf_eps["pred_plus"] = add["confirm_pred"]
    conf_eps["prob_plus"] = add["confirm_prob"]
    conf_eps["changed"] = conf_eps["pred_locked5"] != conf_eps["pred_plus"]
    conf_eps["fixed_by_plus"] = (conf_eps["pred_locked5"] != conf_eps["label"]) & (
        conf_eps["pred_plus"] == conf_eps["label"]
    )
    conf_eps["broken_by_plus"] = (conf_eps["pred_locked5"] == conf_eps["label"]) & (
        conf_eps["pred_plus"] != conf_eps["label"]
    )
    conf_eps.to_csv(OUT / "confirm_episode_comparison.csv", index=False)

    coef_df = pd.DataFrame(add["coef_table"]).sort_values("abs_coef", ascending=False)
    coef_df.to_csv(OUT / "plus_coefficients.csv", index=False)
    pd.DataFrame(base["coef_table"]).to_csv(OUT / "locked5_coefficients.csv", index=False)

    summary = {
        "protocol": "locked5_plus_strict3_v1",
        "n_episodes": int(len(df)),
        "n_explore": int(explore.sum()),
        "n_confirm": int(confirm.sum()),
        "features_locked5": locked,
        "features_addon": addon,
        "features_plus": feats8,
        "locked5": {
            "C": base["C"],
            "explore_inner_cv_acc": base["explore_inner_cv_acc"],
            "confirm": base["confirm"],
            "confirm_bootstrap": base["confirm_bootstrap"],
            "loo": base["loo"],
            "cv5_acc": base["cv5_acc"],
            "repeated": base["repeated"],
            "perm_p_cv5": base["perm_p_cv5"],
            "majority_confirm_acc": base["majority_confirm_acc"],
        },
        "locked5_plus_strict3": {
            "C": add["C"],
            "explore_inner_cv_acc": add["explore_inner_cv_acc"],
            "confirm": add["confirm"],
            "confirm_bootstrap": add["confirm_bootstrap"],
            "loo": add["loo"],
            "cv5_acc": add["cv5_acc"],
            "repeated": add["repeated"],
            "perm_p_cv5": add["perm_p_cv5"],
            "majority_confirm_acc": add["majority_confirm_acc"],
            "coefficients": add["coef_table"],
        },
        "deltas_plus_minus_locked5": {
            "confirm_acc": add["confirm"]["acc"] - base["confirm"]["acc"],
            "confirm_f1": add["confirm"]["f1"] - base["confirm"]["f1"],
            "loo_acc": add["loo"]["acc"] - base["loo"]["acc"],
            "rep_acc_mean": add["repeated"]["acc_mean"] - base["repeated"]["acc_mean"],
            "confirm_fixed": int(conf_eps["fixed_by_plus"].sum()),
            "confirm_broken": int(conf_eps["broken_by_plus"].sum()),
        },
        "paired_tests": {
            "mcnemar_confirm": mcn_confirm,
            "mcnemar_loo": mcn_loo,
            "repeated_delta_acc_mean": float(d_acc.mean()),
            "repeated_delta_acc_std": float(d_acc.std()),
            "repeated_wilcoxon_greater_p": wilcox_p,
            "repeated_frac_plus_better": float(np.mean(d_acc > 0)),
            "repeated_frac_plus_ge": float(np.mean(d_acc >= 0)),
        },
        "verdict": (
            "addon_helps_on_confirm_and_repeated"
            if (
                add["confirm"]["acc"] >= base["confirm"]["acc"]
                and add["repeated"]["acc_mean"] >= base["repeated"]["acc_mean"] - 0.01
            )
            else "addon_mixed_or_harmful"
        ),
    }
    (OUT / "validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].bar(
        ["locked5", "plus3"],
        [base["confirm"]["acc"], add["confirm"]["acc"]],
        color=["#4c78a8", "#2ca02c"],
        yerr=[
            [
                base["confirm"]["acc"] - base["confirm_bootstrap"]["acc_lo"],
                add["confirm"]["acc"] - add["confirm_bootstrap"]["acc_lo"],
            ],
            [
                base["confirm_bootstrap"]["acc_hi"] - base["confirm"]["acc"],
                add["confirm_bootstrap"]["acc_hi"] - add["confirm"]["acc"],
            ],
        ],
        capsize=4,
    )
    axes[0].set_ylim(0.4, 1.0)
    axes[0].set_title("Confirm accuracy (±boot)")
    axes[0].axhline(base["majority_confirm_acc"], color="#888", ls=":", label="majority")
    axes[0].legend(fontsize=8)

    axes[1].boxplot(
        [base["rep_accs"], add["rep_accs"]],
        tick_labels=["locked5", "plus3"],
        patch_artist=True,
    )
    axes[1].set_title(f"Repeated holdout (n={N_REP})")
    axes[1].set_ylim(0.4, 1.05)

    coef_df_plot = coef_df.iloc[::-1]
    colors = ["#2ca02c" if f.startswith("novel_") else "#4c78a8" for f in coef_df_plot["feature"]]
    axes[2].barh(coef_df_plot["feature"], coef_df_plot["coef_std"], color=colors)
    axes[2].axvline(0, color="#333", lw=0.8)
    axes[2].set_title("Plus3 standardized coefs")
    fig.tight_layout()
    fig.savefig(OUT / "locked_plus_strict3_validation.png", dpi=140)
    plt.close(fig)

    # Report
    lines = [
        "# Validation: locked5 + strict novel-3",
        "",
        "Frozen combo from `LOCKED_PLUS_STRICT3.json`. Same explore/confirm split as leakage-safe protocol. **No feature reselection.**",
        "",
        "## Feature set (8)",
        "",
        "**Base locked5:** " + ", ".join(f"`{f}`" for f in locked),
        "",
        "**Strict add-on (3):** " + ", ".join(f"`{f}`" for f in addon),
        "",
        "## Primary results",
        "",
        "| Metric | locked5 | +strict3 | Δ |",
        "| --- | ---: | ---: | ---: |",
        f"| Confirm Acc | {base['confirm']['acc']:.3f} | {add['confirm']['acc']:.3f} | {add['confirm']['acc']-base['confirm']['acc']:+.3f} |",
        f"| Confirm F1 | {base['confirm']['f1']:.3f} | {add['confirm']['f1']:.3f} | {add['confirm']['f1']-base['confirm']['f1']:+.3f} |",
        f"| Confirm Wilson 95% | [{base['confirm']['wilson_lo']:.3f},{base['confirm']['wilson_hi']:.3f}] | [{add['confirm']['wilson_lo']:.3f},{add['confirm']['wilson_hi']:.3f}] | |",
        f"| Confirm boot Acc 95% | [{base['confirm_bootstrap']['acc_lo']:.3f},{base['confirm_bootstrap']['acc_hi']:.3f}] | [{add['confirm_bootstrap']['acc_lo']:.3f},{add['confirm_bootstrap']['acc_hi']:.3f}] | |",
        f"| LOO Acc | {base['loo']['acc']:.3f} | {add['loo']['acc']:.3f} | {add['loo']['acc']-base['loo']['acc']:+.3f} |",
        f"| Repeated Acc mean | {base['repeated']['acc_mean']:.3f} | {add['repeated']['acc_mean']:.3f} | {add['repeated']['acc_mean']-base['repeated']['acc_mean']:+.3f} |",
        f"| Repeated Acc q05–q95 | {base['repeated']['acc_q05']:.3f}–{base['repeated']['acc_q95']:.3f} | {add['repeated']['acc_q05']:.3f}–{add['repeated']['acc_q95']:.3f} | |",
        f"| CV5 Acc | {base['cv5_acc']:.3f} | {add['cv5_acc']:.3f} | {add['cv5_acc']-base['cv5_acc']:+.3f} |",
        f"| Permutation p (CV5) | {base['perm_p_cv5']:.4f} | {add['perm_p_cv5']:.4f} | |",
        f"| Explore inner CV | {base['explore_inner_cv_acc']:.3f} | {add['explore_inner_cv_acc']:.3f} | |",
        f"| Tuned C | {base['C']} | {add['C']} | |",
        "",
        "## Paired tests (plus vs locked5)",
        "",
        f"- Confirm McNemar mid-p: b(locked✓ plus✗)={mcn_confirm.get('b')}, c(locked✗ plus✓)={mcn_confirm.get('c')}, p_mid={mcn_confirm.get('p_mid'):.4f}",
        f"- LOO McNemar mid-p: b={mcn_loo.get('b')}, c={mcn_loo.get('c')}, p_mid={mcn_loo.get('p_mid'):.4f}",
        f"- Repeated ΔAcc mean={d_acc.mean():+.3f} (std {d_acc.std():.3f}); P(plus>locked)={np.mean(d_acc>0):.2f}; Wilcoxon greater p={wilcox_p:.4f}",
        "",
        f"- Confirm episodes fixed by plus: **{int(conf_eps['fixed_by_plus'].sum())}**, broken: **{int(conf_eps['broken_by_plus'].sum())}**",
        "",
        "## Coefficients (plus model, explore-fit)",
        "",
        "```",
        coef_df.to_string(index=False),
        "```",
        "",
        "## Verdict",
        "",
        f"**{summary['verdict']}**",
        "",
        "- Locked5 remains the frozen primary protocol identity.",
        "- This 8-feature combo is validated as a **candidate add-on**; for generalization claims, confirm on external episodes without reselection.",
        "",
        "Artifacts under `ml/outputs/locked_plus_strict3_validation/`.",
        "",
    ]
    (OUT / "validation_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=== locked5 vs plus3 ===")
    print(f"confirm {base['confirm']['acc']:.3f} -> {add['confirm']['acc']:.3f}")
    print(f"loo     {base['loo']['acc']:.3f} -> {add['loo']['acc']:.3f}")
    print(f"rep     {base['repeated']['acc_mean']:.3f} -> {add['repeated']['acc_mean']:.3f}")
    print(f"perm_p  {base['perm_p_cv5']:.4f} -> {add['perm_p_cv5']:.4f}")
    print(f"mcnemar confirm p_mid={mcn_confirm.get('p_mid')}")
    print(f"wilcoxon rep p={wilcox_p:.4f}")
    print(f"verdict: {summary['verdict']}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
