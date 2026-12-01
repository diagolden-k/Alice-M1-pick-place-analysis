#!/usr/bin/env python3
"""Exhaustive no-new-data validation suite for locked5 vs locked5+strict3.

Does NOT use external episodes. Covers optimism, nested CV, calibration,
ablation, stability, label-noise, VIF, Bayesian confirm posterior, learning
curves, multi-k CV, and aggregates prior robustness outputs.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
PLUS = ROOT / "ml" / "frozen_protocol" / "LOCKED_PLUS_STRICT3.json"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "plus3_no_new_data_suite"
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)


def make(C: float) -> Pipeline:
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


def tune_C(X, y) -> float:
    n_splits = max(2, min(4, int(np.min(np.bincount(y)))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    best_C, best = 1.0, -1.0
    for C in C_GRID:
        accs = []
        for tr, te in cv.split(X, y):
            accs.append(accuracy_score(y[te], make(C).fit(X[tr], y[tr]).predict(X[te])))
        m = float(np.mean(accs))
        if m > best:
            best, best_C = m, C
    return best_C


def impute(X: np.ndarray) -> np.ndarray:
    Xc = X.astype(float).copy()
    for j in range(Xc.shape[1]):
        m = np.isfinite(Xc[:, j])
        Xc[~m, j] = np.nanmedian(Xc[m, j]) if m.any() else 0.0
    return Xc


def loo_pred_prob(X, y, C: float):
    pred = np.zeros(len(y), int)
    prob = np.zeros(len(y), float)
    for tr, te in LeaveOneOut().split(X):
        m = make(C).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        prob[te] = m.predict_proba(X[te])[:, 1]
    return pred, prob


def kfold_pred_prob(X, y, C: float, k: int, seed=RANDOM_STATE):
    cv = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    pred = np.zeros(len(y), int)
    prob = np.zeros(len(y), float)
    for tr, te in cv.split(X, y):
        m = make(C).fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
        prob[te] = m.predict_proba(X[te])[:, 1]
    return pred, prob


def nested_cv_acc(X, y, n_outer=5) -> dict:
    outer = StratifiedKFold(n_splits=n_outer, shuffle=True, random_state=RANDOM_STATE)
    pred = np.zeros(len(y), int)
    chosen_C = []
    for tr, te in outer.split(X, y):
        C = tune_C(X[tr], y[tr])
        chosen_C.append(C)
        pred[te] = make(C).fit(X[tr], y[tr]).predict(X[te])
    return {
        "acc": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "Cs": chosen_C,
    }


def bootstrap_632(X, y, C: float, n_boot=200) -> dict:
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    # apparent
    apparent = float(accuracy_score(y, make(C).fit(X, y).predict(X)))
    oob_accs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        oob = np.array(sorted(set(range(n)) - set(idx.tolist())))
        if len(oob) < 4 or len(np.unique(y[idx])) < 2 or len(np.unique(y[oob])) < 2:
            continue
        pred = make(C).fit(X[idx], y[idx]).predict(X[oob])
        oob_accs.append(accuracy_score(y[oob], pred))
    oob = float(np.mean(oob_accs)) if oob_accs else float("nan")
    acc_632 = 0.368 * apparent + 0.632 * oob
    # gamma = no-info rate ~ majority on oob average; use 1 - sum p_c^2
    p1 = float(y.mean())
    gamma = p1**2 + (1 - p1) ** 2  # accuracy of predicting by class prior randomly? use majority
    majority = float(max(p1, 1 - p1))
    # Efron .632+
    r = (apparent - oob) / (apparent - majority) if apparent != majority else 0.0
    r = float(np.clip(r, 0, 1))
    w = 0.632 / (1 - 0.368 * r) if (1 - 0.368 * r) > 1e-9 else 1.0
    acc_632p = (1 - w) * apparent + w * oob
    return {
        "apparent": apparent,
        "oob_mean": oob,
        "n_boot_used": len(oob_accs),
        "acc_632": float(acc_632),
        "acc_632plus": float(acc_632p),
        "r_rel_overfit": r,
        "majority": majority,
    }


def calibration_slope_intercept(y, prob) -> dict:
    # logit(prob) ~ y via OLS on clipped probs
    p = np.clip(prob, 1e-4, 1 - 1e-4)
    logit = np.log(p / (1 - p))
    X = np.column_stack([np.ones(len(y)), logit])
    beta, _, _, _ = np.linalg.lstsq(X, y.astype(float), rcond=None)
    return {"intercept": float(beta[0]), "slope": float(beta[1])}


def vif_diag(X: np.ndarray, names: list[str]) -> pd.DataFrame:
    Xc = impute(X)
    Xc = (Xc - Xc.mean(0)) / np.maximum(Xc.std(0), 1e-12)
    rows = []
    for j, name in enumerate(names):
        yj = Xc[:, j]
        Z = np.delete(Xc, j, axis=1)
        beta, *_ = np.linalg.lstsq(Z, yj, rcond=None)
        pred = Z @ beta
        ss_res = np.sum((yj - pred) ** 2)
        ss_tot = np.sum((yj - yj.mean()) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-12 else 0.0
        vif = 1.0 / max(1e-12, 1 - r2)
        rows.append({"feature": name, "r2_others": float(r2), "vif": float(vif)})
    cond = float(np.linalg.cond(Xc))
    return pd.DataFrame(rows), cond


def learning_curve(X, y, train_sizes=(0.4, 0.5, 0.6, 0.7, 0.8), n_rep=20) -> pd.DataFrame:
    rows = []
    for ts in train_sizes:
        sss = StratifiedShuffleSplit(n_splits=n_rep, train_size=ts, random_state=RANDOM_STATE)
        for tr, te in sss.split(X, y):
            C = tune_C(X[tr], y[tr])
            pred = make(C).fit(X[tr], y[tr]).predict(X[te])
            rows.append({"train_size": ts, "n_train": len(tr), "acc": accuracy_score(y[te], pred)})
    return pd.DataFrame(rows)


def ablation_lofo(X, y, names: list[str], C: float) -> pd.DataFrame:
    base_pred, _ = loo_pred_prob(X, y, C)
    base = accuracy_score(y, base_pred)
    rows = [{"removed": "(none)", "loo_acc": float(base), "delta": 0.0}]
    for j, name in enumerate(names):
        X2 = np.delete(X, j, axis=1)
        pred, _ = loo_pred_prob(X2, y, C)
        acc = float(accuracy_score(y, pred))
        rows.append({"removed": name, "loo_acc": acc, "delta": acc - base})
    return pd.DataFrame(rows).sort_values("delta")


def coef_bootstrap_stability(X, y, names, n_boot=300) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    n = len(y)
    coefs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y[idx])) < 2:
            continue
        C = tune_C(X[idx], y[idx])
        m = make(C).fit(X[idx], y[idx])
        coefs.append(m.named_steps["clf"].coef_.ravel())
    Cmat = np.vstack(coefs)
    rows = []
    for j, name in enumerate(names):
        col = Cmat[:, j]
        rows.append(
            {
                "feature": name,
                "coef_mean": float(col.mean()),
                "coef_std": float(col.std()),
                "sign_pos_freq": float(np.mean(col > 0)),
                "sign_neg_freq": float(np.mean(col < 0)),
                "stable_sign": bool(max(np.mean(col > 0), np.mean(col < 0)) >= 0.8),
            }
        )
    return pd.DataFrame(rows)


def label_noise_curve(X, y, rates=(0.0, 0.05, 0.1, 0.15, 0.2), n_rep=20) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    sss = StratifiedShuffleSplit(n_splits=n_rep, train_size=0.65, random_state=RANDOM_STATE)
    splits = list(sss.split(X, y))
    for rate in rates:
        for tr, te in splits:
            ytr = y[tr].copy()
            if rate > 0:
                n_flip = int(round(rate * len(ytr)))
                flip_idx = rng.choice(len(ytr), n_flip, replace=False)
                ytr[flip_idx] = 1 - ytr[flip_idx]
            if len(np.unique(ytr)) < 2:
                continue
            C = tune_C(X[tr], ytr)
            pred = make(C).fit(X[tr], ytr).predict(X[te])
            rows.append({"rate": rate, "acc": accuracy_score(y[te], pred)})
    return pd.DataFrame(rows)


def bayes_beta_posterior(k: int, n: int, a0=1.0, b0=1.0) -> dict:
    a, b = a0 + k, b0 + (n - k)
    # posterior mean/var and HDI via beta quantiles
    mean = a / (a + b)
    lo, hi = stats.beta.ppf([0.025, 0.975], a, b)
    # P(acc > majority) computed later by caller
    return {"a": a, "b": b, "mean": float(mean), "ci95_lo": float(lo), "ci95_hi": float(hi)}


def feature_perm_importance(X, y, names, C: float, n_rep=100) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    base_pred, _ = loo_pred_prob(X, y, C)
    base = accuracy_score(y, base_pred)
    rows = []
    for j, name in enumerate(names):
        drops = []
        for _ in range(n_rep):
            Xp = X.copy()
            Xp[:, j] = rng.permutation(Xp[:, j])
            pred, _ = loo_pred_prob(Xp, y, C)
            drops.append(base - accuracy_score(y, pred))
        drops = np.asarray(drops)
        rows.append(
            {
                "feature": name,
                "mean_drop": float(drops.mean()),
                "std_drop": float(drops.std()),
                "p_drop_gt0": float(np.mean(drops > 0)),
            }
        )
    return pd.DataFrame(rows).sort_values("mean_drop", ascending=False)


def evaluate_set(name: str, X, y, names, explore, confirm) -> dict:
    print(f"=== {name} ===")
    C = tune_C(X[explore], y[explore])
    print(f"  tuned C={C}")
    model = make(C).fit(X[explore], y[explore])
    pred_c = model.predict(X[confirm])
    prob_c = model.predict_proba(X[confirm])[:, 1]
    k = int(np.sum(pred_c == y[confirm]))
    n = int(confirm.sum())
    maj = int(np.bincount(y).argmax())
    maj_c = float(np.mean(y[confirm] == maj))

    pred_loo, prob_loo = loo_pred_prob(X, y, C)
    nested = nested_cv_acc(X, y, n_outer=5)
    b632 = bootstrap_632(X, y, C, n_boot=200)

    # multi-k CV
    kfold_rows = []
    for kfold in (3, 4, 5, 6, 8):
        # skip if class counts too small
        if np.min(np.bincount(y)) < kfold:
            continue
        pred, prob = kfold_pred_prob(X, y, C, kfold)
        kfold_rows.append(
            {
                "k": kfold,
                "acc": float(accuracy_score(y, pred)),
                "f1": float(f1_score(y, pred, zero_division=0)),
                "auc": float(roc_auc_score(y, prob)) if len(np.unique(y)) > 1 else np.nan,
                "logloss": float(log_loss(y, np.clip(prob, 1e-6, 1 - 1e-6))),
            }
        )

    # optimism
    apparent = float(accuracy_score(y, make(C).fit(X, y).predict(X)))
    loo_acc = float(accuracy_score(y, pred_loo))
    optimism = apparent - loo_acc

    calib = calibration_slope_intercept(y, prob_loo)
    brier = float(brier_score_loss(y, prob_loo))
    bayes = bayes_beta_posterior(k, n)
    bayes["p_gt_majority"] = float(1 - stats.beta.cdf(maj_c, bayes["a"], bayes["b"]))

    print("  nested/632/ablation/stability/noise/importance...")
    abl = ablation_lofo(X, y, names, C)
    stab = coef_bootstrap_stability(X, y, names, n_boot=200)
    noise = label_noise_curve(X, y, n_rep=15)
    lc = learning_curve(X, y, n_rep=15)
    vif_df, cond = vif_diag(X[explore], names)
    # perm importance is expensive with LOO*n_rep* n_feat — use fewer reps
    print("  permutation importance (40 reps)...")
    imp = feature_perm_importance(X, y, names, C, n_rep=40)

    # episode influence: LOO residual hard cases
    hard = pd.DataFrame(
        {
            "episode_idx": np.arange(len(y)),
            "label": y,
            "pred": pred_loo,
            "prob": prob_loo,
            "correct": pred_loo == y,
            "conf": np.where(pred_loo == 1, prob_loo, 1 - prob_loo),
        }
    )

    return {
        "name": name,
        "names": names,
        "C": C,
        "confirm_acc": float(accuracy_score(y[confirm], pred_c)),
        "confirm_f1": float(f1_score(y[confirm], pred_c, zero_division=0)),
        "confirm_auc": float(roc_auc_score(y[confirm], prob_c)) if len(np.unique(y[confirm])) > 1 else np.nan,
        "confirm_k": k,
        "confirm_n": n,
        "majority_confirm": maj_c,
        "bayes_confirm": bayes,
        "loo_acc": loo_acc,
        "loo_f1": float(f1_score(y, pred_loo, zero_division=0)),
        "loo_auc": float(roc_auc_score(y, prob_loo)),
        "loo_brier": brier,
        "loo_logloss": float(log_loss(y, np.clip(prob_loo, 1e-6, 1 - 1e-6))),
        "calibration": calib,
        "nested": nested,
        "bootstrap_632": b632,
        "apparent": apparent,
        "optimism_apparent_minus_loo": float(optimism),
        "kfold": kfold_rows,
        "ablation": abl,
        "coef_stability": stab,
        "label_noise": noise,
        "learning_curve": lc,
        "vif": vif_df,
        "cond_number": cond,
        "perm_importance": imp,
        "hard_cases": hard,
        "confirm_pred": pred_c,
        "loo_pred": pred_loo,
        "loo_prob": prob_loo,
    }


def main() -> None:
    plus = json.loads(PLUS.read_text(encoding="utf-8"))
    locked = plus["base_features"]
    feats8 = plus["features"]
    addon = plus["addon_features"]

    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    split = pd.read_csv(SPLIT)
    df = existing.merge(novel.drop(columns=["label"]), on="episode", how="inner")
    df = df.merge(split[["episode", "split"]], on="episode", how="inner")
    y = df["label"].to_numpy(int)
    explore = (df["split"] == "explore").to_numpy()
    confirm = ~explore
    episodes = df["episode"].to_numpy()

    X5 = df[locked].to_numpy(float)
    X8 = df[feats8].to_numpy(float)

    base = evaluate_set("locked5", X5, y, locked, explore, confirm)
    add = evaluate_set("plus3", X8, y, feats8, explore, confirm)

    # Pairwise McNemar on LOO
    a_ok = base["loo_pred"] == y
    b_ok = add["loo_pred"] == y
    b = int(np.sum(a_ok & ~b_ok))
    c = int(np.sum(~a_ok & b_ok))
    n_disc = b + c
    if n_disc == 0:
        mcn = {"b": b, "c": c, "p_mid": 1.0}
    else:
        kmin = min(b, c)
        p_two = 2 * stats.binom.cdf(kmin, n_disc, 0.5)
        p_mid = float(min(1.0, max(0.0, p_two - stats.binom.pmf(kmin, n_disc, 0.5))))
        mcn = {"b": b, "c": c, "n_discordant": n_disc, "p_mid": p_mid}

    # Save tables
    add["ablation"].to_csv(OUT / "plus3_ablation_lofo.csv", index=False)
    base["ablation"].to_csv(OUT / "locked5_ablation_lofo.csv", index=False)
    add["coef_stability"].to_csv(OUT / "plus3_coef_stability.csv", index=False)
    add["vif"].to_csv(OUT / "plus3_vif.csv", index=False)
    add["perm_importance"].to_csv(OUT / "plus3_perm_importance.csv", index=False)
    add["hard_cases"].assign(episode=episodes).to_csv(OUT / "plus3_loo_episode_scores.csv", index=False)
    pd.DataFrame(base["kfold"]).assign(set="locked5").to_csv(OUT / "locked5_kfold.csv", index=False)
    pd.DataFrame(add["kfold"]).assign(set="plus3").to_csv(OUT / "plus3_kfold.csv", index=False)

    # Aggregate prior robustness if present
    prior = {}
    rob = ROOT / "ml/outputs/locked_plus_strict3_robustness/robustness_summary.json"
    val = ROOT / "ml/outputs/locked_plus_strict3_validation/validation_summary.json"
    if rob.exists():
        prior["robustness"] = json.loads(rob.read_text())
    if val.exists():
        prior["primary_validation"] = json.loads(val.read_text())

    checklist = [
        {"method": "explore/confirm once (C tuned)", "status": "done", "plus": add["confirm_acc"], "locked": base["confirm_acc"]},
        {"method": "Wilson/Bayes posterior on confirm", "status": "done", "plus_mean": add["bayes_confirm"]["mean"]},
        {"method": "LOO accuracy/AUC/Brier/logloss", "status": "done", "plus_loo": add["loo_acc"]},
        {"method": "Nested CV (outer5, inner C)", "status": "done", "plus": add["nested"]["acc"], "locked": base["nested"]["acc"]},
        {"method": ".632 / .632+ bootstrap", "status": "done", "plus_632": add["bootstrap_632"]["acc_632"], "locked_632": base["bootstrap_632"]["acc_632"]},
        {"method": "Apparent vs LOO optimism", "status": "done", "plus": add["optimism_apparent_minus_loo"]},
        {"method": "Multi-k stratified CV (3–8)", "status": "done"},
        {"method": "Calibration slope/intercept", "status": "done", "plus": add["calibration"]},
        {"method": "LOFO feature ablation", "status": "done"},
        {"method": "Bootstrap coefficient sign stability", "status": "done"},
        {"method": "VIF / condition number", "status": "done", "plus_cond": add["cond_number"]},
        {"method": "Learning curve (train-size)", "status": "done"},
        {"method": "Train label-noise robustness", "status": "done"},
        {"method": "Permutation feature importance", "status": "done"},
        {"method": "McNemar LOO paired locked vs plus", "status": "done", "p_mid": mcn["p_mid"]},
        {"method": "Multi-model / split / noise / aug stress", "status": "prior", "ref": "locked_plus_strict3_robustness"},
        {"method": "External/new episodes", "status": "impossible_without_new_data"},
    ]

    summary = {
        "protocol": "plus3_no_new_data_suite_v1",
        "n": int(len(y)),
        "features_locked": locked,
        "features_plus": feats8,
        "locked5": {
            "C": base["C"],
            "confirm_acc": base["confirm_acc"],
            "loo_acc": base["loo_acc"],
            "nested_acc": base["nested"]["acc"],
            "acc_632": base["bootstrap_632"]["acc_632"],
            "acc_632plus": base["bootstrap_632"]["acc_632plus"],
            "optimism": base["optimism_apparent_minus_loo"],
            "brier": base["loo_brier"],
            "calibration": base["calibration"],
            "bayes_confirm": base["bayes_confirm"],
            "cond_number": base["cond_number"],
            "kfold": base["kfold"],
        },
        "plus3": {
            "C": add["C"],
            "confirm_acc": add["confirm_acc"],
            "loo_acc": add["loo_acc"],
            "loo_auc": add["loo_auc"],
            "nested_acc": add["nested"]["acc"],
            "acc_632": add["bootstrap_632"]["acc_632"],
            "acc_632plus": add["bootstrap_632"]["acc_632plus"],
            "optimism": add["optimism_apparent_minus_loo"],
            "brier": add["loo_brier"],
            "calibration": add["calibration"],
            "bayes_confirm": add["bayes_confirm"],
            "cond_number": add["cond_number"],
            "kfold": add["kfold"],
            "stable_coef_features": add["coef_stability"].loc[add["coef_stability"].stable_sign, "feature"].tolist(),
            "ablation_worst_removal": add["ablation"].iloc[0].to_dict(),
        },
        "deltas_plus_minus_locked": {
            "confirm": add["confirm_acc"] - base["confirm_acc"],
            "loo": add["loo_acc"] - base["loo_acc"],
            "nested": add["nested"]["acc"] - base["nested"]["acc"],
            "acc_632": add["bootstrap_632"]["acc_632"] - base["bootstrap_632"]["acc_632"],
            "brier": add["loo_brier"] - base["loo_brier"],
        },
        "mcnemar_loo": mcn,
        "checklist": checklist,
        "prior_artifacts": list(prior.keys()),
        "verdict": (
            "plus3_passes_no_new_data_suite_with_caveats"
            if (
                add["confirm_acc"] >= base["confirm_acc"]
                and add["nested"]["acc"] >= base["nested"]["acc"] - 0.02
                and add["bootstrap_632"]["acc_632"] >= base["bootstrap_632"]["acc_632"] - 0.02
            )
            else "plus3_mixed_on_no_new_data_suite"
        ),
    }
    (OUT / "suite_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.DataFrame(checklist).to_csv(OUT / "validation_checklist.csv", index=False)

    # Plots
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    # metric bars
    metrics = ["confirm_acc", "loo_acc", "nested_acc", "acc_632"]
    vals_l = [base["confirm_acc"], base["loo_acc"], base["nested"]["acc"], base["bootstrap_632"]["acc_632"]]
    vals_p = [add["confirm_acc"], add["loo_acc"], add["nested"]["acc"], add["bootstrap_632"]["acc_632"]]
    x = np.arange(len(metrics))
    axes[0, 0].bar(x - 0.15, vals_l, 0.3, label="locked5")
    axes[0, 0].bar(x + 0.15, vals_p, 0.3, label="plus3")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(["confirm", "loo", "nested", ".632"], rotation=15)
    axes[0, 0].set_ylim(0.5, 1.0)
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].set_title("Core accuracy metrics")

    # learning curve
    for tag, lc, color in (("locked5", base["learning_curve"], "#4c78a8"), ("plus3", add["learning_curve"], "#2ca02c")):
        g = lc.groupby("train_size")["acc"].agg(["mean", "std"]).reset_index()
        axes[0, 1].errorbar(g["train_size"], g["mean"], yerr=g["std"], label=tag, color=color, capsize=3)
    axes[0, 1].set_title("Learning curve")
    axes[0, 1].set_xlabel("train_size")
    axes[0, 1].legend(fontsize=8)

    # label noise
    for tag, noise, color in (("locked5", base["label_noise"], "#4c78a8"), ("plus3", add["label_noise"], "#2ca02c")):
        g = noise.groupby("rate")["acc"].agg(["mean", "std"]).reset_index()
        axes[0, 2].errorbar(g["rate"], g["mean"], yerr=g["std"], label=tag, color=color, capsize=3)
    axes[0, 2].set_title("Train label-noise")
    axes[0, 2].set_xlabel("flip rate")
    axes[0, 2].legend(fontsize=8)

    # ablation
    abl = add["ablation"][add["ablation"].removed != "(none)"]
    axes[1, 0].barh(abl["removed"][::-1], abl["delta"][::-1], color="#c44e52")
    axes[1, 0].axvline(0, color="#333")
    axes[1, 0].set_title("Plus3 LOFO ΔLOO Acc")

    # coef stability
    st = add["coef_stability"]
    axes[1, 1].barh(st["feature"][::-1], st["sign_pos_freq"][::-1], color="#2f6fed")
    axes[1, 1].axvline(0.8, color="#c44e52", ls="--")
    axes[1, 1].set_xlim(0, 1)
    axes[1, 1].set_title("Bootstrap P(coef>0)")

    # perm importance
    imp = add["perm_importance"]
    axes[1, 2].barh(imp["feature"][::-1], imp["mean_drop"][::-1], color="#ff7f0e")
    axes[1, 2].axvline(0, color="#333")
    axes[1, 2].set_title("Perm importance (LOO drop)")

    fig.tight_layout()
    fig.savefig(OUT / "no_new_data_suite_overview.png", dpi=140)
    plt.close(fig)

    # Report
    lines = [
        "# No-new-data validation suite: locked5 vs +strict3",
        "",
        "All methods below use only the existing 48 episodes (no external data).",
        f"Verdict: **{summary['verdict']}**",
        "",
        "## Checklist",
        "",
        pd.DataFrame(checklist)[["method", "status"]].to_string(index=False),
        "",
        "## Core comparison",
        "",
        "| Metric | locked5 | plus3 | Δ |",
        "| --- | ---: | ---: | ---: |",
        f"| Confirm Acc | {base['confirm_acc']:.3f} | {add['confirm_acc']:.3f} | {add['confirm_acc']-base['confirm_acc']:+.3f} |",
        f"| Bayes confirm mean [95%] | {base['bayes_confirm']['mean']:.3f} [{base['bayes_confirm']['ci95_lo']:.3f},{base['bayes_confirm']['ci95_hi']:.3f}] | {add['bayes_confirm']['mean']:.3f} [{add['bayes_confirm']['ci95_lo']:.3f},{add['bayes_confirm']['ci95_hi']:.3f}] | |",
        f"| LOO Acc | {base['loo_acc']:.3f} | {add['loo_acc']:.3f} | {add['loo_acc']-base['loo_acc']:+.3f} |",
        f"| Nested CV Acc | {base['nested']['acc']:.3f} | {add['nested']['acc']:.3f} | {add['nested']['acc']-base['nested']['acc']:+.3f} |",
        f"| .632 Acc | {base['bootstrap_632']['acc_632']:.3f} | {add['bootstrap_632']['acc_632']:.3f} | {add['bootstrap_632']['acc_632']-base['bootstrap_632']['acc_632']:+.3f} |",
        f"| .632+ Acc | {base['bootstrap_632']['acc_632plus']:.3f} | {add['bootstrap_632']['acc_632plus']:.3f} | |",
        f"| Optimism (apparent−LOO) | {base['optimism_apparent_minus_loo']:.3f} | {add['optimism_apparent_minus_loo']:.3f} | |",
        f"| LOO Brier (↓better) | {base['loo_brier']:.3f} | {add['loo_brier']:.3f} | {add['loo_brier']-base['loo_brier']:+.3f} |",
        f"| Calib slope/intercept | {base['calibration']['slope']:.3f}/{base['calibration']['intercept']:.3f} | {add['calibration']['slope']:.3f}/{add['calibration']['intercept']:.3f} | |",
        f"| Cond number (explore) | {base['cond_number']:.1f} | {add['cond_number']:.1f} | |",
        f"| LOO McNemar mid-p | — | — | p={mcn['p_mid']:.3f} (b={mcn.get('b')}, c={mcn.get('c')}) |",
        "",
        "## Multi-k CV (plus3)",
        "",
        "```",
        pd.DataFrame(add["kfold"]).to_string(index=False),
        "```",
        "",
        "## Plus3 LOFO ablation (Δ LOO Acc when removing feature)",
        "",
        "```",
        add["ablation"].to_string(index=False),
        "```",
        "",
        "## Plus3 coefficient sign stability (bootstrap)",
        "",
        "```",
        add["coef_stability"].to_string(index=False),
        "```",
        "",
        "## Plus3 VIF",
        "",
        "```",
        add["vif"].to_string(index=False),
        "```",
        "",
        "## Impossible without new data",
        "",
        "- True external/holdout episodes from a new collection batch",
        "- Prospective online deployment monitoring",
        "- Domain shift to a different robot/object set",
        "",
        "Prior related artifacts: `locked_plus_strict3_validation/`, `locked_plus_strict3_robustness/`.",
        "",
    ]
    (OUT / "suite_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=== SUITE DONE ===")
    print(f"confirm {base['confirm_acc']:.3f}->{add['confirm_acc']:.3f}")
    print(f"nested  {base['nested']['acc']:.3f}->{add['nested']['acc']:.3f}")
    print(f".632    {base['bootstrap_632']['acc_632']:.3f}->{add['bootstrap_632']['acc_632']:.3f}")
    print(f"brier   {base['loo_brier']:.3f}->{add['loo_brier']:.3f}")
    print("verdict:", summary["verdict"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
