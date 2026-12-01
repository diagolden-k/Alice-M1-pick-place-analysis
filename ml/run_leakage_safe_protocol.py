#!/usr/bin/env python3
"""Leakage-safe locked-feature protocol for N=48 tip-over classification.

- Features are frozen in ml/frozen_protocol/LOCKED_FEATURES.json (no reselection).
- Stratified explore/confirm split: tune C on explore only; score confirm once.
- Reports intervals, majority baseline, permutation p, and explore-only quality metric.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "ml" / "frozen_protocol" / "LOCKED_FEATURES.json"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
FEAT = ROOT / "viz" / "outputs" / "episode_phase_features.csv"
OUT = ROOT / "ml" / "outputs" / "leakage_safe_protocol"
RANDOM_STATE = 42


def load_lock() -> dict:
    return json.loads(LOCK_PATH.read_text(encoding="utf-8"))


def load_feature_frame() -> pd.DataFrame:
    if CACHE.exists():
        raw = pd.read_csv(CACHE)
        return raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    return pd.read_csv(FEAT)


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


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    x1 = x1[np.isfinite(x1)]
    x0 = x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return 0.0
    sp = np.sqrt(
        ((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1))
        / (len(x1) + len(x0) - 2)
    )
    if sp < 1e-12:
        return 0.0
    return float((x1.mean() - x0.mean()) / sp)


def tune_C(X: np.ndarray, y: np.ndarray, C_grid: list[float], n_splits: int = 5) -> tuple[float, float]:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    best_C, best_acc = C_grid[0], -1.0
    for C in C_grid:
        scores = []
        for tr, te in cv.split(X, y):
            clf = make_logreg(C)
            clf.fit(X[tr], y[tr])
            scores.append(accuracy_score(y[te], clf.predict(X[te])))
        mean_acc = float(np.mean(scores))
        if mean_acc > best_acc:
            best_acc, best_C = mean_acc, C
    return best_C, best_acc


def oof_predict(X: np.ndarray, y: np.ndarray, C: float, cv) -> tuple[np.ndarray, np.ndarray]:
    pred = np.zeros(len(y), dtype=int)
    prob = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y):
        clf = make_logreg(C)
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
        prob[te] = clf.predict_proba(X[te])[:, 1]
    return pred, prob


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, n_boot: int = 2000, alpha: float = 0.05):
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
    accs = np.asarray(accs)
    f1s = np.asarray(f1s)
    return {
        "accuracy": {
            "mean": float(accs.mean()),
            "lo": float(np.quantile(accs, alpha / 2)),
            "hi": float(np.quantile(accs, 1 - alpha / 2)),
        },
        "f1": {
            "mean": float(f1s.mean()),
            "lo": float(np.quantile(f1s, alpha / 2)),
            "hi": float(np.quantile(f1s, 1 - alpha / 2)),
        },
        "n_boot_used": int(len(accs)),
    }


def permutation_p(X: np.ndarray, y: np.ndarray, C: float, n_perm: int = 500) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    pred, _ = oof_predict(X, y, C, cv)
    real = accuracy_score(y, pred)
    rng = np.random.default_rng(RANDOM_STATE)
    null = []
    for i in range(n_perm):
        yp = rng.permutation(y)
        # retune lightly would leak null structure; keep C fixed for conservative null under locked protocol
        p, _ = oof_predict(X, yp, C, cv)
        null.append(accuracy_score(yp, p))
    null = np.asarray(null)
    pval = float((1 + np.sum(null >= real)) / (1 + n_perm))
    return {
        "accuracy": real,
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
        "pvalue": pval,
        "n_permutations": n_perm,
    }


def build_quality_terms(df: pd.DataFrame, features: list[str], idx: np.ndarray) -> list[dict]:
    y = df["label"].to_numpy(int)[idx]
    terms = []
    raw_w = []
    for f in features:
        x = df[f].to_numpy(float)[idx]
        d = cohens_d(x, y)
        q05, q95 = np.nanpercentile(x, [5, 95])
        terms.append(
            {
                "feature": f,
                "direction": "invert" if d < 0 else "as_is",
                "cohens_d_explore": d,
                "q05": float(q05),
                "q95": float(q95),
            }
        )
        raw_w.append(abs(d))
    raw_w = np.asarray(raw_w, dtype=float)
    if raw_w.sum() <= 0:
        w = np.ones(len(features)) / len(features)
    else:
        w = raw_w / raw_w.sum()
    for t, wi in zip(terms, w):
        t["weight"] = float(wi)
    return terms


def score_quality(df: pd.DataFrame, terms: list[dict], idx: np.ndarray) -> np.ndarray:
    out = np.zeros(len(idx), dtype=float)
    for i, row_i in enumerate(idx):
        s = 0.0
        row = df.iloc[int(row_i)]
        for t in terms:
            x = float(row[t["feature"]])
            lo, hi = t["q05"], t["q95"]
            u = (np.clip(x, lo, hi) - lo) / (hi - lo if hi > lo else 1.0)
            if t["direction"] == "invert":
                u = 1.0 - u
            s += t["weight"] * u
        out[i] = 100.0 * s
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lock = load_lock()
    features = lock["features"]
    C_grid = lock["hyperparams"]["C_grid"]
    explore_frac = float(lock["split"]["explore_frac"])

    df = load_feature_frame()
    missing = [f for f in features if f not in df.columns]
    if missing:
        raise SystemExit(f"Missing locked features in data: {missing}")

    y = df["label"].to_numpy(int)
    episodes = df["episode"].to_numpy(int)
    X = df[features].to_numpy(float)
    n = len(y)
    majority = float(max((y == 1).mean(), (y == 0).mean()))

    splitter = StratifiedShuffleSplit(
        n_splits=1,
        train_size=explore_frac,
        random_state=int(lock["split"]["random_state"]),
    )
    explore_idx, confirm_idx = next(splitter.split(X, y))
    explore_idx = np.sort(explore_idx)
    confirm_idx = np.sort(confirm_idx)

    best_C, explore_cv_acc = tune_C(X[explore_idx], y[explore_idx], C_grid)
    clf = make_logreg(best_C)
    clf.fit(X[explore_idx], y[explore_idx])

    confirm_pred = clf.predict(X[confirm_idx])
    confirm_prob = clf.predict_proba(X[confirm_idx])[:, 1]
    confirm_acc = float(accuracy_score(y[confirm_idx], confirm_pred))
    confirm_f1 = float(f1_score(y[confirm_idx], confirm_pred))
    try:
        confirm_auc = float(roc_auc_score(y[confirm_idx], confirm_prob))
    except ValueError:
        confirm_auc = float("nan")
    confirm_ci = bootstrap_ci(y[confirm_idx], confirm_pred)

    # Secondary: LOO with C retuned inside each fold on locked features only
    loo_pred = np.zeros(n, dtype=int)
    loo_prob = np.zeros(n, dtype=float)
    loo_C = []
    for tr, te in LeaveOneOut().split(X):
        C_i, _ = tune_C(X[tr], y[tr], C_grid, n_splits=4)
        m = make_logreg(C_i)
        m.fit(X[tr], y[tr])
        loo_pred[te] = m.predict(X[te])
        loo_prob[te] = m.predict_proba(X[te])[:, 1]
        loo_C.append(C_i)
    loo_acc = float(accuracy_score(y, loo_pred))
    loo_f1 = float(f1_score(y, loo_pred))
    loo_auc = float(roc_auc_score(y, loo_prob))

    # Permutation on full data with locked features, C fixed to explore-best
    perm = permutation_p(X, y, best_C, n_perm=400)

    # Quality metric: fit on explore, evaluate on confirm (no P_success blend)
    q_terms = build_quality_terms(df, features, explore_idx)
    q_confirm = score_quality(df, q_terms, confirm_idx)
    q_corr = float(np.corrcoef(q_confirm, y[confirm_idx])[0, 1]) if len(np.unique(y[confirm_idx])) > 1 else float("nan")

    # Refit on all data after lock (deployment artifact; not primary claim)
    deploy = make_logreg(best_C)
    deploy.fit(X, y)
    bundle = {
        "model": deploy,
        "features": features,
        "protocol_id": lock["protocol_id"],
        "best_C_from_explore": best_C,
        "soft_leakage_acknowledged": lock.get("soft_leakage_acknowledged", True),
        "primary_claim": "use confirm metrics from leakage_safe_summary.json, not in-sample score",
    }
    joblib.dump(bundle, OUT / "locked_logreg.joblib")
    joblib.dump(
        {
            "model": clf,
            "features": features,
            "protocol_id": lock["protocol_id"],
            "fit_on": "explore_only",
            "best_C": best_C,
        },
        OUT / "explore_fit_logreg.joblib",
    )

    split_table = pd.DataFrame(
        {
            "episode": episodes,
            "label": y,
            "split": np.where(np.isin(np.arange(n), confirm_idx), "confirm", "explore"),
        }
    )
    split_table.to_csv(OUT / "explore_confirm_split.csv", index=False)

    confirm_detail = pd.DataFrame(
        {
            "episode": episodes[confirm_idx],
            "label": y[confirm_idx],
            "pred": confirm_pred,
            "P_success": confirm_prob,
            "quality_explore_weights": q_confirm,
        }
    )
    confirm_detail.to_csv(OUT / "confirm_predictions.csv", index=False)

    summary = {
        "protocol_id": lock["protocol_id"],
        "n_episodes": n,
        "n_features_locked": len(features),
        "features": features,
        "majority_baseline": majority,
        "explore": {
            "n": int(len(explore_idx)),
            "n_success": int((y[explore_idx] == 1).sum()),
            "n_fail": int((y[explore_idx] == 0).sum()),
            "best_C": best_C,
            "inner_cv_acc": explore_cv_acc,
        },
        "confirm_primary": {
            "n": int(len(confirm_idx)),
            "n_success": int((y[confirm_idx] == 1).sum()),
            "n_fail": int((y[confirm_idx] == 0).sum()),
            "accuracy": confirm_acc,
            "f1": confirm_f1,
            "roc_auc": confirm_auc,
            "lift_vs_majority": confirm_acc - majority,
            "bootstrap_ci": confirm_ci,
        },
        "secondary": {
            "loo_acc": loo_acc,
            "loo_f1": loo_f1,
            "loo_auc": loo_auc,
            "loo_C_mode": int(pd.Series(loo_C).mode().iloc[0]),
            "permutation": perm,
        },
        "quality_metric": {
            "fit_on": "explore_only",
            "eval_on": "confirm_only",
            "blend_P_success": False,
            "corr_with_label_confirm": q_corr,
            "terms": q_terms,
        },
        "caveats": [
            "Feature identities carry historical soft leakage from earlier shortlists on these 48 episodes.",
            "Confirm Acc is the primary internal claim; still not an external holdout.",
            "Deploy model refit on all data is for inference convenience only — do not cite its in-sample Acc.",
        ],
        "verdict": "locked_signal_with_confirm_ci",
    }
    (OUT / "leakage_safe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "quality_metric_explore_fit.json").write_text(
        json.dumps(
            {
                "formula": "score = 100 * sum_i w_i * u_i  (no classifier blend)",
                "weights_from": "explore Cohen's d",
                "terms": q_terms,
                "confirm_corr_with_label": q_corr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Plot confirm CI vs baselines
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    labels = ["majority", "confirm Acc", "locked LOO"]
    vals = [majority, confirm_acc, loo_acc]
    colors = ["#8a8a8a", "#2f6fed", "#5b5b5b"]
    ax.bar(labels, vals, color=colors, width=0.55)
    yerr = np.array(
        [
            [confirm_ci["accuracy"]["mean"] - confirm_ci["accuracy"]["lo"]],
            [confirm_ci["accuracy"]["hi"] - confirm_ci["accuracy"]["mean"]],
        ]
    )
    ax.errorbar(
        [1],
        [confirm_ci["accuracy"]["mean"]],
        yerr=yerr,
        fmt="none",
        ecolor="black",
        capsize=6,
    )
    ax.set_ylim(0.4, 1.02)
    ax.set_ylabel("Accuracy")
    ax.set_title("Leakage-safe locked k=5 LogReg")
    ax.axhline(majority, color="#bbbbbb", lw=1, ls="--")
    fig.tight_layout()
    fig.savefig(OUT / "confirm_vs_baseline.png", dpi=140)
    plt.close(fig)

    # Report
    ci = confirm_ci["accuracy"]
    lines = [
        "# Leakage-safe protocol results",
        "",
        f"- Protocol: `{lock['protocol_id']}`",
        f"- Locked features (k={len(features)}): " + ", ".join(f"`{f}`" for f in features),
        f"- Split: explore={len(explore_idx)} / confirm={len(confirm_idx)} (stratified, seed={lock['split']['random_state']})",
        f"- Model: LogReg, C={best_C} (tuned on explore inner CV only)",
        "",
        "## Primary claim (confirm once)",
        "",
        f"- **Confirm Acc = {confirm_acc:.3f}** (F1={confirm_f1:.3f}, AUC={confirm_auc:.3f})",
        f"- Bootstrap 95% CI (Acc): **[{ci['lo']:.3f}, {ci['hi']:.3f}]**",
        f"- Majority baseline = {majority:.3f}; lift = {confirm_acc - majority:+.3f}",
        "",
        "## Secondary (uncertainty / sanity)",
        "",
        f"- Locked LOO Acc = {loo_acc:.3f} (F1={loo_f1:.3f})",
        f"- Explore inner-CV Acc = {explore_cv_acc:.3f}",
        f"- Permutation p(acc) = {perm['pvalue']:.4f} (null mean={perm['null_mean']:.3f})",
        "",
        "## Quality metric (no circular P blend)",
        "",
        f"- Weights/directions fit on explore only; scored on confirm.",
        f"- corr(quality, label) on confirm = **{q_corr:.3f}**",
        "",
        "## Caveats",
        "",
    ]
    for c in summary["caveats"]:
        lines.append(f"- {c}")
    lines += [
        "",
        "## Artifacts",
        "",
        "- `leakage_safe_summary.json`",
        "- `explore_confirm_split.csv`",
        "- `confirm_predictions.csv`",
        "- `quality_metric_explore_fit.json`",
        "- `explore_fit_logreg.joblib` / `locked_logreg.joblib`",
        "- `confirm_vs_baseline.png`",
        "",
        "## Verdict",
        "",
        "```",
        summary["verdict"],
        "```",
        "",
    ]
    (OUT / "leakage_safe_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=== leakage-safe protocol ===")
    print(f"features({len(features)}): {features}")
    print(f"explore={len(explore_idx)} confirm={len(confirm_idx)} C={best_C}")
    print(f"CONFIRM Acc={confirm_acc:.3f} CI=[{ci['lo']:.3f},{ci['hi']:.3f}] lift={confirm_acc-majority:+.3f}")
    print(f"LOO Acc={loo_acc:.3f}  perm_p={perm['pvalue']:.4f}  quality_corr_confirm={q_corr:.3f}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
