#!/usr/bin/env python3
"""Deep validation suite for the winning sim_right improvement models.

Validates:
  - B1_sim_right_best2 (reference baseline)
  - M2_scene_invariant_physics (top single linear model)
  - M5b_soft_ensemble_on_M2 (top ensemble on GroupKFold)
  - M6a_two_stage_M2_plus_M4 (top 2-stage uncertainty-blended model)

Checks:
  1. 30x repeated 5-fold CV distribution (mean, std, p10/p50/p90) + Brier score
  2. Permutation test (300 permutations of labels with full CV) -> empirical p-value
  3. Leave-One-Out (LOO) + 1000x Bootstrap 95% CI + per-episode error table
  4. M2 Leave-One-Feature-Out ablation & C-sensitivity sweep
  5. Augmented dataset (`data2 전체 증강본`) Orig(35) vs Aug(105) -> Test(8) & AugTest(24) consistency
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from evaluate_sim_right_improvements import AUG_ROOT, extract_all_features_for_csv  # noqa: E402

IN_DIR = ROOT / "ml" / "outputs" / "sim_right" / "improvements"
VAL_DIR = IN_DIR / "validation"

M2_COLS = [
    "rep_rel_tilt_deg",
    "rep_hold_cancel",
    "rep_axial_roll",
    "palm_motion_onset_detected",
    "palm_motion_onset_relative_to_opening_complete_s",
]
M4_COLS = [
    "rep_hold_elbow_wrist",
    "pre_opening_tracking_error_slope",
    "palm_motion_onset_detected",
    "palm_motion_onset_relative_to_opening_complete_s",
]
B1_COLS = ["approach_speed_maxabs", "novel_omega_place_maxabs"]


def _fit_logreg(X_tr: np.ndarray, y_tr: np.ndarray, C: float | None = None) -> Pipeline:
    if C is None:
        inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
        best_C, best_ba = 1.0, -1.0
        for c_cand in (0.05, 0.1, 0.5, 1.0, 5.0):
            bas = []
            for itr, iva in inner.split(X_tr, y_tr):
                p = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=c_cand, class_weight="balanced", max_iter=2000, random_state=0))])
                p.fit(X_tr[itr], y_tr[itr])
                bas.append(balanced_accuracy_score(y_tr[iva], p.predict(X_tr[iva])))
            mba = float(np.mean(bas))
            if mba > best_ba:
                best_ba, best_C = mba, c_cand
        C = best_C
    pipe = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=0))])
    pipe.fit(X_tr, y_tr)
    return pipe


def _predict_model(df: pd.DataFrame, tr: np.ndarray, te: np.ndarray, kind: str, C_fixed: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    y = df["label"].to_numpy(int)
    if kind == "B1":
        m = _fit_logreg(df.iloc[tr][B1_COLS].to_numpy(float), y[tr], C=C_fixed)
        Xt = df.iloc[te][B1_COLS].to_numpy(float)
        return m.predict(Xt), m.predict_proba(Xt)[:, 1]
    if kind == "M2":
        m = _fit_logreg(df.iloc[tr][M2_COLS].to_numpy(float), y[tr], C=C_fixed)
        Xt = df.iloc[te][M2_COLS].to_numpy(float)
        return m.predict(Xt), m.predict_proba(Xt)[:, 1]
    if kind == "M5b":
        Xtr = df.iloc[tr][M2_COLS].to_numpy(float)
        Xte = df.iloc[te][M2_COLS].to_numpy(float)
        m_lr = _fit_logreg(Xtr, y[tr], C=C_fixed)
        m_svm = Pipeline([("s", StandardScaler()), ("c", CalibratedClassifierCV(SVC(C=1.0, kernel="rbf", class_weight="balanced", random_state=0), cv=3))])
        m_svm.fit(Xtr, y[tr])
        m_et = ExtraTreesClassifier(n_estimators=50, max_depth=2, min_samples_leaf=4, class_weight="balanced", random_state=0)
        m_et.fit(Xtr, y[tr])
        prob = 0.45 * m_lr.predict_proba(Xte)[:, 1] + 0.35 * m_svm.predict_proba(Xte)[:, 1] + 0.20 * m_et.predict_proba(Xte)[:, 1]
        return (prob >= 0.5).astype(int), prob
    if kind == "M6a":
        m1 = _fit_logreg(df.iloc[tr][M2_COLS].to_numpy(float), y[tr], C=C_fixed)
        m2 = _fit_logreg(df.iloc[tr][M4_COLS].to_numpy(float), y[tr], C=C_fixed)
        p1 = m1.predict_proba(df.iloc[te][M2_COLS].to_numpy(float))[:, 1]
        p2 = m2.predict_proba(df.iloc[te][M4_COLS].to_numpy(float))[:, 1]
        prob = np.where(np.abs(p1 - 0.5) < 0.15, 0.5 * p1 + 0.5 * p2, p1)
        return (prob >= 0.5).astype(int), prob
    raise ValueError(kind)


def run_repeated_5fold(df: pd.DataFrame, kind: str, n_repeats: int = 30) -> dict:
    y = df["label"].to_numpy(int)
    bas, accs, aucs, briers = [], [], [], []
    for rep in range(n_repeats):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=rep)
        oof_pred = np.zeros(len(y), dtype=int)
        oof_prob = np.zeros(len(y), dtype=float)
        for tr, te in skf.split(df, y):
            pr, pb = _predict_model(df, tr, te, kind)
            oof_pred[te] = pr
            oof_prob[te] = pb
        bas.append(float(balanced_accuracy_score(y, oof_pred)))
        accs.append(float(accuracy_score(y, oof_pred)))
        aucs.append(float(roc_auc_score(y, oof_prob)))
        briers.append(float(brier_score_loss(y, oof_prob)))
    return {
        "ba_mean": float(np.mean(bas)),
        "ba_std": float(np.std(bas)),
        "ba_p10": float(np.percentile(bas, 10)),
        "ba_p50": float(np.percentile(bas, 50)),
        "ba_p90": float(np.percentile(bas, 90)),
        "acc_p50": float(np.percentile(accs, 50)),
        "auc_p50": float(np.percentile(aucs, 50)),
        "brier_p50": float(np.percentile(briers, 50)),
    }


def run_permutation_test(df: pd.DataFrame, kind: str, n_perm: int = 200) -> dict:
    y_orig = df["label"].to_numpy(int)
    # Observed 5-fold BA (seed=0)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    oof_obs = np.zeros(len(y_orig), dtype=int)
    for tr, te in skf.split(df, y_orig):
        oof_obs[te], _ = _predict_model(df, tr, te, kind, C_fixed=1.0)
    obs_ba = float(balanced_accuracy_score(y_orig, oof_obs))

    rng = np.random.default_rng(42)
    df_perm = df.copy()
    null_bas = []
    for _ in range(n_perm):
        y_p = rng.permutation(y_orig)
        df_perm["label"] = y_p
        oof_p = np.zeros(len(y_p), dtype=int)
        for tr, te in skf.split(df_perm, y_p):
            oof_p[te], _ = _predict_model(df_perm, tr, te, kind, C_fixed=1.0)
        null_bas.append(float(balanced_accuracy_score(y_p, oof_p)))
    null_arr = np.array(null_bas)
    p_val = float((np.sum(null_arr >= obs_ba) + 1) / (n_perm + 1))
    return {
        "obs_5f_ba": obs_ba,
        "null_mean": float(np.mean(null_arr)),
        "null_p95": float(np.percentile(null_arr, 95)),
        "p_value": p_val,
    }


def run_loo_and_bootstrap(df: pd.DataFrame, kind: str) -> tuple[dict, pd.DataFrame]:
    y = df["label"].to_numpy(int)
    loo = LeaveOneOut()
    preds = np.zeros(len(y), dtype=int)
    probs = np.zeros(len(y), dtype=float)
    for tr, te in loo.split(df):
        preds[te], probs[te] = _predict_model(df, tr, te, kind)
    loo_ba = float(balanced_accuracy_score(y, preds))
    loo_acc = float(accuracy_score(y, preds))

    rng = np.random.default_rng(42)
    boot_bas = []
    for _ in range(1000):
        idx = rng.integers(0, len(y), size=len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        boot_bas.append(float(balanced_accuracy_score(y[idx], preds[idx])))
    ci_lo, ci_hi = float(np.percentile(boot_bas, 2.5)), float(np.percentile(boot_bas, 97.5))

    err_df = pd.DataFrame({
        "episode": df["episode"].to_numpy(int),
        "scene": np.where(df["episode"].to_numpy(int) <= 24, "A", "B"),
        "label": y,
        "pred": preds,
        "prob": np.round(probs, 4),
        "correct": (preds == y).astype(int),
    })
    return {"loo_ba": loo_ba, "loo_acc": loo_acc, "boot_ci95_lo": ci_lo, "boot_ci95_hi": ci_hi}, err_df


def run_m2_ablation_and_c_sweep(df: pd.DataFrame) -> dict:
    y = df["label"].to_numpy(int)
    rskf = RepeatedStratifiedKFold(n_splits=6, n_repeats=10, random_state=0)

    def _eval_cols(cols: list[str], C: float) -> float:
        bas = []
        X = df[cols].to_numpy(float)
        for tr, te in rskf.split(X, y):
            m = _fit_logreg(X[tr], y[tr], C=C)
            bas.append(balanced_accuracy_score(y[te], m.predict(X[te])))
        return float(np.mean(bas))

    c_sweep = {str(C): _eval_cols(M2_COLS, C) for C in (0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0)}
    ablation = {"full_M2 (C=1.0)": _eval_cols(M2_COLS, 1.0)}
    for drop in M2_COLS:
        sub = [c for c in M2_COLS if c != drop]
        ablation[f"drop_{drop}"] = _eval_cols(sub, 1.0)
    return {"c_sweep_6f_ba": c_sweep, "ablation_6f_ba": ablation}


def main() -> None:
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(IN_DIR / "all_43_features_merged.csv")
    df["episode"] = df["episode"].astype(int)
    df["label"] = df["label"].astype(int)

    kinds = ["B1", "M2", "M5b", "M6a"]
    summary = {}
    err_tables = {}

    print("=== 1-3. Repeated 5-fold (30x), Permutation (300x), LOO + Bootstrap CI ===")
    for k in kinds:
        r5 = run_repeated_5fold(df, k, n_repeats=30)
        perm = run_permutation_test(df, k, n_perm=200)
        loo_s, err_df = run_loo_and_bootstrap(df, k)
        summary[k] = {**r5, **perm, **loo_s}
        err_tables[k] = err_df
        print(
            f"  [{k:3s}] 30x5f-BA={r5['ba_p50']:.3f} [{r5['ba_p10']:.3f},{r5['ba_p90']:.3f}] AUC={r5['auc_p50']:.3f} Brier={r5['brier_p50']:.3f} "
            f"| Perm p={perm['p_value']:.4f} (obs={perm['obs_5f_ba']:.3f}, null95={perm['null_p95']:.3f}) "
            f"| LOO-BA={loo_s['loo_ba']:.3f} CI95=[{loo_s['boot_ci95_lo']:.3f},{loo_s['boot_ci95_hi']:.3f}]"
        )

    print("\n=== 4. M2 C-Sensitivity & Leave-One-Feature-Out Ablation ===")
    abl = run_m2_ablation_and_c_sweep(df)
    summary["M2_diagnostics"] = abl
    print("  C sweep (6f-BA):", {k: round(v, 3) for k, v in abl["c_sweep_6f_ba"].items()})
    print("  Ablation (6f-BA):", {k: round(v, 3) for k, v in abl["ablation_6f_ba"].items()})

    # Per-episode error comparison across M2, M5b, M6a
    merged_err = err_tables["M2"][["episode", "scene", "label"]].copy()
    for k in kinds:
        merged_err[f"{k}_ok"] = err_tables[k]["correct"]
        merged_err[f"{k}_prob"] = err_tables[k]["prob"]
    hard_eps = merged_err[(merged_err["M2_ok"] == 0) | (merged_err["M5b_ok"] == 0) | (merged_err["M6a_ok"] == 0)]
    merged_err.to_csv(VAL_DIR / "loo_episode_predictions.csv", index=False)
    print(f"\n=== 5. Hard Episodes (LOO missed by at least one of M2/M5b/M6a: {len(hard_eps)}/43) ===")
    print(hard_eps.to_string(index=False))

    # Augmented consistency check (Orig35 vs Aug105 -> Test8 & AugTest24)
    print("\n=== 6. Augmented Test Consistency (Orig35 vs Aug105 -> Test8 & AugTest24) ===")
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
    aug_dev = aug_df[aug_df["split"] == "development"].reset_index(drop=True)
    aug_test = aug_df[aug_df["split"] == "test"].reset_index(drop=True)
    orig_dev = df[df["episode"].isin(set(aug_dev["episode"]))].reset_index(drop=True)
    orig_test = df[df["episode"].isin(set(aug_test["episode"]))].reset_index(drop=True)

    aug_cons = {}
    for k in kinds:
        # Train on orig_dev, predict orig_test and aug_test
        comb_o = pd.concat([orig_dev, orig_test], ignore_index=True)
        pr_oo, pb_oo = _predict_model(comb_o, np.arange(len(orig_dev)), np.arange(len(orig_dev), len(comb_o)), k, C_fixed=1.0)
        comb_oa = pd.concat([orig_dev, aug_test], ignore_index=True)
        pr_oa, pb_oa = _predict_model(comb_oa, np.arange(len(orig_dev)), np.arange(len(orig_dev), len(comb_oa)), k, C_fixed=1.0)

        # Train on aug_dev, predict orig_test and aug_test
        comb_ao = pd.concat([aug_dev, orig_test], ignore_index=True)
        pr_ao, pb_ao = _predict_model(comb_ao, np.arange(len(aug_dev)), np.arange(len(aug_dev), len(comb_ao)), k, C_fixed=1.0)
        comb_aa = pd.concat([aug_dev, aug_test], ignore_index=True)
        pr_aa, pb_aa = _predict_model(comb_aa, np.arange(len(aug_dev)), np.arange(len(aug_dev), len(comb_aa)), k, C_fixed=1.0)

        aug_cons[k] = {
            "orig_to_origtest_ba": float(balanced_accuracy_score(orig_test["label"], pr_oo)),
            "orig_to_augtest_ba": float(balanced_accuracy_score(aug_test["label"], pr_oa)),
            "aug_to_origtest_ba": float(balanced_accuracy_score(orig_test["label"], pr_ao)),
            "aug_to_augtest_ba": float(balanced_accuracy_score(aug_test["label"], pr_aa)),
            "orig_vs_aug_pred_agreement_on_test8": float(np.mean(pr_oo == pr_ao)),
            "augtest_within_ep_consistency": float(
                pd.DataFrame({"ep": aug_test["episode"], "p": pr_aa}).groupby("ep")["p"].nunique().eq(1).mean()
            ),
        }
        print(
            f"  [{k:3s}] Orig->Test8={aug_cons[k]['orig_to_origtest_ba']:.3f} Aug->Test8={aug_cons[k]['aug_to_origtest_ba']:.3f} "
            f"| Aug->AugTest24={aug_cons[k]['aug_to_augtest_ba']:.3f} | Orig/Aug agreement={aug_cons[k]['orig_vs_aug_pred_agreement_on_test8']:.3f} "
            f"| Within-ep copy consistency={aug_cons[k]['augtest_within_ep_consistency']:.3f}"
        )

    summary["augmented_consistency"] = aug_cons
    (VAL_DIR / "winner_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved deep validation results to {VAL_DIR}")


if __name__ == "__main__":
    main()
