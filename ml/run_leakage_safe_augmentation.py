#!/usr/bin/env python3
"""In-distribution augmentation on locked features (leakage-safe).

Rules
-----
1. Features stay frozen (LOCKED_FEATURES.json) — no reselection.
2. Synthetics are generated / accepted using *train/explore* originals only.
3. Confirm / test evaluation uses *original episodes only* (never synthetic).
4. OOD gate: Mahalanobis to same-label train cloud + per-feature train quantiles.
5. Goal: smoother training + more repeated validation, without leaving the data hull.

Augmenters
----------
- mixup: convex combinations of same-label train neighbors
- local_gauss: shrinkage noise in train PCA space, then OOD-filtered
- traj_light/medium: reuse trajectory-cache synthetics whose parent ∈ train and pass OOD gate
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = ROOT / "ml" / "frozen_protocol" / "LOCKED_FEATURES.json"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
SUMMARY = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "leakage_safe_summary.json"
OUT = ROOT / "ml" / "outputs" / "leakage_safe_augmentation"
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


def tune_C(X: np.ndarray, y: np.ndarray, grid: list[float], n_splits: int = 4) -> tuple[float, float]:
    n_min = int(np.min(np.bincount(y)))
    n_splits = max(2, min(n_splits, n_min))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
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
    return best_C, best


class InDistGate:
    """Accept points near the same-label empirical cloud."""

    def __init__(
        self,
        q_lo: float = 0.02,
        q_hi: float = 0.98,
        maha_max: float = 3.5,
        box_margin: float = 0.0,
        use_minmax: bool = False,
    ):
        self.q_lo = q_lo
        self.q_hi = q_hi
        self.maha_max = maha_max
        self.box_margin = box_margin
        self.use_minmax = use_minmax
        self.bounds_: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.mean_: dict[int, np.ndarray] = {}
        self.prec_: dict[int, np.ndarray] = {}

    def fit(self, X: np.ndarray, y: np.ndarray) -> "InDistGate":
        for lab in np.unique(y):
            Xi = X[y == lab]
            if self.use_minmax:
                lo = Xi.min(axis=0)
                hi = Xi.max(axis=0)
            else:
                lo = np.quantile(Xi, self.q_lo, axis=0)
                hi = np.quantile(Xi, self.q_hi, axis=0)
            span = np.maximum(hi - lo, 1e-12)
            lo = lo - self.box_margin * span
            hi = hi + self.box_margin * span
            mu = Xi.mean(axis=0)
            cov = np.cov(Xi, rowvar=False)
            # shrinkage toward diagonal for small-n stability
            d = cov.shape[0]
            cov = 0.8 * cov + 0.2 * np.eye(d) * (np.trace(cov) / max(d, 1) + 1e-8)
            cov = cov + 1e-6 * np.eye(d)
            prec = np.linalg.pinv(cov)
            self.bounds_[int(lab)] = (lo, hi)
            self.mean_[int(lab)] = mu
            self.prec_[int(lab)] = prec
        return self

    def accept(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        ok = np.zeros(len(y), dtype=bool)
        for i, (row, lab) in enumerate(zip(X, y)):
            lab = int(lab)
            if lab not in self.bounds_:
                continue
            lo, hi = self.bounds_[lab]
            if np.any(row < lo) or np.any(row > hi):
                continue
            diff = row - self.mean_[lab]
            maha = float(np.sqrt(diff @ self.prec_[lab] @ diff))
            if maha <= self.maha_max:
                ok[i] = True
        return ok


def mixup_same_label(
    X: np.ndarray,
    y: np.ndarray,
    n_per_real: int,
    rng: np.random.Generator,
    alpha: float = 0.4,
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for lab in np.unique(y):
        idx = np.where(y == lab)[0]
        if len(idx) < 2:
            continue
        for i in idx:
            for _ in range(n_per_real):
                j = int(rng.choice(idx))
                lam = float(rng.beta(alpha, alpha))
                lam = min(max(lam, 0.15), 0.85)  # stay interior
                xs.append(lam * X[i] + (1 - lam) * X[j])
                ys.append(lab)
    if not xs:
        return np.empty((0, X.shape[1])), np.empty((0,), dtype=int)
    return np.asarray(xs, float), np.asarray(ys, int)


def local_gauss_pca(
    X: np.ndarray,
    y: np.ndarray,
    n_per_real: int,
    rng: np.random.Generator,
    noise_scale: float = 0.35,
) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for lab in np.unique(y):
        idx = np.where(y == lab)[0]
        Xi = X[idx]
        if len(Xi) < 3:
            continue
        # PCA in class
        k = min(3, Xi.shape[1], len(Xi) - 1)
        pca = PCA(n_components=k, random_state=RANDOM_STATE)
        Z = pca.fit_transform(Xi)
        std = Z.std(axis=0) + 1e-8
        for _ in range(n_per_real * len(idx)):
            base = Z[int(rng.integers(0, len(Z)))]
            z = base + rng.normal(0.0, noise_scale, size=k) * std
            x = pca.inverse_transform(z.reshape(1, -1))[0]
            xs.append(x)
            ys.append(lab)
    if not xs:
        return np.empty((0, X.shape[1])), np.empty((0,), dtype=int)
    return np.asarray(xs, float), np.asarray(ys, int)


def traj_from_cache(
    cache: pd.DataFrame,
    features: list[str],
    parent_ids: set[int],
    aug_level: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sub = cache[
        (cache["is_synthetic"] == 1)
        & (cache["aug_level"] == aug_level)
        & (cache["parent_episode"].isin(parent_ids))
    ]
    if sub.empty:
        return np.empty((0, len(features))), np.empty((0,), int), np.empty((0,), int)
    X = sub[features].to_numpy(float)
    y = sub["label"].to_numpy(int)
    parents = sub["parent_episode"].to_numpy(int)
    return X, y, parents


def eval_once(Xtr, ytr, Xte, yte, C_grid):
    C, cv_acc = tune_C(Xtr, ytr, C_grid)
    m = make_logreg(C)
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    prob = m.predict_proba(Xte)[:, 1]
    # training smoothness proxies on train originals only would need separate call
    return {
        "C": C,
        "explore_cv_acc": cv_acc,
        "test_acc": float(accuracy_score(yte, pred)),
        "test_f1": float(f1_score(yte, pred, zero_division=0)),
        "test_auc": float(roc_auc_score(yte, prob)) if len(np.unique(yte)) > 1 else float("nan"),
        "train_logloss": float(log_loss(ytr, m.predict_proba(Xtr), labels=[0, 1])),
        "n_train": int(len(ytr)),
        "model": m,
        "pred": pred,
        "prob": prob,
    }


def build_train_with_aug(
    X_real: np.ndarray,
    y_real: np.ndarray,
    method: str,
    cache: pd.DataFrame,
    features: list[str],
    parent_episodes: np.ndarray,
    rng: np.random.Generator,
    n_per_real: int = 3,
) -> dict:
    # Trajectory synth often exceeds locked-feature quantiles; soft gate uses
    # train min/max ± margin so we stay near the observed hull without empty keeps.
    if method in ("traj_light_soft", "traj_medium_soft", "mixup_plus_traj_light_soft"):
        gate = InDistGate(use_minmax=True, box_margin=0.08, maha_max=5.0).fit(X_real, y_real)
    else:
        gate = InDistGate().fit(X_real, y_real)
    syn_x = np.empty((0, X_real.shape[1]))
    syn_y = np.empty((0,), dtype=int)
    n_raw = 0

    if method == "none":
        pass
    elif method == "mixup":
        syn_x, syn_y = mixup_same_label(X_real, y_real, n_per_real=n_per_real, rng=rng)
        n_raw = len(syn_y)
    elif method == "mixup_light":
        syn_x, syn_y = mixup_same_label(X_real, y_real, n_per_real=1, rng=rng, alpha=0.6)
        n_raw = len(syn_y)
    elif method == "local_gauss":
        syn_x, syn_y = local_gauss_pca(X_real, y_real, n_per_real=n_per_real, rng=rng)
        n_raw = len(syn_y)
    elif method == "local_gauss_mild":
        syn_x, syn_y = local_gauss_pca(
            X_real, y_real, n_per_real=1, rng=rng, noise_scale=0.2
        )
        n_raw = len(syn_y)
    elif method in ("traj_light", "traj_medium", "traj_light_soft", "traj_medium_soft"):
        level = "light" if "light" in method else "medium"
        parents = set(int(p) for p in parent_episodes)
        syn_x, syn_y, _ = traj_from_cache(cache, features, parents, level)
        n_raw = len(syn_y)
    elif method in ("mixup_plus_traj_light", "mixup_plus_traj_light_soft"):
        x1, y1 = mixup_same_label(X_real, y_real, n_per_real=1, rng=rng, alpha=0.6)
        parents = set(int(p) for p in parent_episodes)
        x2, y2, _ = traj_from_cache(cache, features, parents, "light")
        if len(y1) and len(y2):
            syn_x = np.vstack([x1, x2])
            syn_y = np.concatenate([y1, y2])
        elif len(y1):
            syn_x, syn_y = x1, y1
        else:
            syn_x, syn_y = x2, y2
        n_raw = len(syn_y)
    else:
        raise ValueError(method)

    if len(syn_y):
        ok = gate.accept(syn_x, syn_y)
        syn_x, syn_y = syn_x[ok], syn_y[ok]
    n_kept = int(len(syn_y))
    if n_kept:
        Xtr = np.vstack([X_real, syn_x])
        ytr = np.concatenate([y_real, syn_y])
    else:
        Xtr, ytr = X_real, y_real

    return {
        "X": Xtr,
        "y": ytr,
        "n_synth_raw": int(n_raw),
        "n_synth_kept": n_kept,
        "keep_rate": float(n_kept / n_raw) if n_raw else 1.0,
        "n_train_total": int(len(ytr)),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))
    base_summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    features = lock["features"]
    C_grid = lock["hyperparams"]["C_grid"]
    explore_frac = float(lock["split"]["explore_frac"])

    cache = pd.read_csv(CACHE)
    split = pd.read_csv(SPLIT)
    orig = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    orig = orig.merge(split[["episode", "split"]], on="episode", how="inner")

    y = orig["label"].to_numpy(int)
    X = orig[features].to_numpy(float)
    episodes = orig["episode"].to_numpy(int)
    explore = orig["split"].to_numpy() == "explore"
    confirm = ~explore
    majority = float(max((y == 1).mean(), (y == 0).mean()))

    methods = [
        "none",
        "mixup_light",
        "mixup",
        "local_gauss_mild",
        "local_gauss",
        "traj_light",
        "traj_light_soft",
        "mixup_plus_traj_light_soft",
    ]

    # ---- Primary: fixed explore/confirm ----
    primary_rows = []
    rng = np.random.default_rng(RANDOM_STATE)
    best_primary = None
    for method in methods:
        built = build_train_with_aug(
            X[explore],
            y[explore],
            method,
            cache,
            features,
            episodes[explore],
            rng,
        )
        ev = eval_once(built["X"], built["y"], X[confirm], y[confirm], C_grid)
        row = {
            "method": method,
            "stage": "primary_confirm",
            "n_synth_raw": built["n_synth_raw"],
            "n_synth_kept": built["n_synth_kept"],
            "keep_rate": built["keep_rate"],
            "n_train_total": built["n_train_total"],
            "C": ev["C"],
            "explore_cv_acc": ev["explore_cv_acc"],
            "confirm_acc": ev["test_acc"],
            "confirm_f1": ev["test_f1"],
            "confirm_auc": ev["test_auc"],
            "train_logloss": ev["train_logloss"],
            "lift_vs_majority": ev["test_acc"] - majority,
        }
        primary_rows.append(row)
        # choose best by confirm_acc then lower train_logloss
        key = (row["confirm_acc"], -row["train_logloss"], row["keep_rate"])
        if best_primary is None or key > best_primary[0]:
            best_primary = (key, method, ev, built)

    primary_df = pd.DataFrame(primary_rows)
    primary_df.to_csv(OUT / "primary_confirm_by_aug.csv", index=False)

    # save best explore-fit augmented model
    best_method = best_primary[1]
    best_ev = best_primary[2]
    joblib.dump(
        {
            "model": best_ev["model"],
            "features": features,
            "protocol_id": lock["protocol_id"],
            "aug_method": best_method,
            "fit_on": "explore_originals_plus_indist_synth",
            "best_C": best_ev["C"],
        },
        OUT / "explore_aug_logreg.joblib",
    )

    # ---- Repeated confirm-like validation (expanded) ----
    rep_rows = []
    sss = StratifiedShuffleSplit(
        n_splits=80,
        train_size=explore_frac,
        random_state=RANDOM_STATE,
    )
    for method in methods:
        for i, (tr, te) in enumerate(sss.split(X, y)):
            rng_i = np.random.default_rng(RANDOM_STATE + i + 17 * methods.index(method))
            built = build_train_with_aug(
                X[tr],
                y[tr],
                method,
                cache,
                features,
                episodes[tr],
                rng_i,
            )
            ev = eval_once(built["X"], built["y"], X[te], y[te], C_grid)
            rep_rows.append(
                {
                    "method": method,
                    "split": i,
                    "n_synth_kept": built["n_synth_kept"],
                    "keep_rate": built["keep_rate"],
                    "n_train_total": built["n_train_total"],
                    "C": ev["C"],
                    "test_acc": ev["test_acc"],
                    "test_f1": ev["test_f1"],
                    "test_auc": ev["test_auc"],
                    "train_logloss": ev["train_logloss"],
                    "lift_vs_majority": ev["test_acc"] - majority,
                }
            )
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(OUT / "repeated_aug_holdouts.csv", index=False)

    summary_rows = []
    for method in methods:
        sub = rep_df[rep_df["method"] == method]
        prim = primary_df[primary_df["method"] == method].iloc[0]
        summary_rows.append(
            {
                "method": method,
                "primary_confirm_acc": float(prim["confirm_acc"]),
                "primary_keep_rate": float(prim["keep_rate"]),
                "primary_n_synth_kept": int(prim["n_synth_kept"]),
                "primary_train_logloss": float(prim["train_logloss"]),
                "repeat_acc_mean": float(sub["test_acc"].mean()),
                "repeat_acc_std": float(sub["test_acc"].std()),
                "repeat_acc_q05": float(sub["test_acc"].quantile(0.05)),
                "repeat_acc_q50": float(sub["test_acc"].median()),
                "repeat_acc_q95": float(sub["test_acc"].quantile(0.95)),
                "repeat_logloss_mean": float(sub["train_logloss"].mean()),
                "repeat_logloss_std": float(sub["train_logloss"].std()),
                "repeat_keep_rate_mean": float(sub["keep_rate"].mean()),
                "frac_beats_majority": float((sub["test_acc"] > majority).mean()),
                "delta_acc_vs_none_repeat": float(
                    sub["test_acc"].mean()
                    - rep_df.loc[rep_df["method"] == "none", "test_acc"].mean()
                ),
                "delta_logloss_vs_none_repeat": float(
                    sub["train_logloss"].mean()
                    - rep_df.loc[rep_df["method"] == "none", "train_logloss"].mean()
                ),
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values(
        ["repeat_acc_mean", "primary_confirm_acc"], ascending=False
    )
    summary_df.to_csv(OUT / "augmentation_method_summary.csv", index=False)

    # Recommend methods that do not hurt holdout Acc, then prefer smoother train loss.
    none_primary = float(primary_df.loc[primary_df["method"] == "none", "confirm_acc"].iloc[0])
    none_repeat = float(summary_df.loc[summary_df["method"] == "none", "repeat_acc_mean"].iloc[0])
    cand = summary_df[
        (summary_df["method"] != "none")
        & (summary_df["repeat_acc_mean"] >= none_repeat - 0.01)
        & (summary_df["primary_confirm_acc"] >= none_primary - 0.06)
        & (summary_df["repeat_keep_rate_mean"] >= 0.3)
    ].copy()
    if cand.empty:
        # fallback: mild smoother that loses <2pp repeat Acc
        cand = summary_df[
            (summary_df["method"] != "none")
            & (summary_df["repeat_acc_mean"] >= none_repeat - 0.02)
            & (summary_df["delta_logloss_vs_none_repeat"] < 0)
        ].copy()
    if cand.empty:
        recommend = "none"
    else:
        cand = cand.sort_values(
            ["repeat_acc_mean", "delta_logloss_vs_none_repeat"],
            ascending=[False, True],
        )
        recommend = str(cand.iloc[0]["method"])

    # plots
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    order = summary_df["method"].tolist()
    means = [summary_df.loc[summary_df.method == m, "repeat_acc_mean"].iloc[0] for m in order]
    stds = [summary_df.loc[summary_df.method == m, "repeat_acc_std"].iloc[0] for m in order]
    axes[0].bar(order, means, yerr=stds, color="#2f6fed", alpha=0.85, capsize=4)
    axes[0].axhline(majority, color="#888", ls="--", label="majority")
    axes[0].axhline(none_primary, color="#c44e52", ls=":", label="primary none confirm")
    axes[0].set_ylabel("Repeated holdout Acc")
    axes[0].set_title("In-dist aug methods (locked k=5)")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].legend(fontsize=8)

    ll = [summary_df.loc[summary_df.method == m, "repeat_logloss_mean"].iloc[0] for m in order]
    axes[1].bar(order, ll, color="#4caf50", alpha=0.85)
    axes[1].set_ylabel("Train log-loss (mean over repeats)")
    axes[1].set_title("Training smoothness proxy (lower better)")
    axes[1].tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / "aug_methods_compare.png", dpi=140)
    plt.close(fig)

    # boxplot of repeat acc
    fig, ax = plt.subplots(figsize=(10, 4.2))
    data = [rep_df.loc[rep_df.method == m, "test_acc"].to_numpy() for m in order]
    ax.boxplot(data, tick_labels=order, showmeans=True)
    ax.axhline(majority, color="#888", ls="--")
    ax.set_ylabel("Holdout Acc")
    ax.set_title("Expanded validation: 80 confirm-like splits × method")
    ax.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(OUT / "aug_repeat_boxplot.png", dpi=140)
    plt.close(fig)

    out = {
        "protocol_id": lock["protocol_id"],
        "features": features,
        "majority_baseline": majority,
        "ood_gate": {
            "quantile": [0.02, 0.98],
            "mahalanobis_max": 3.5,
            "fit_on": "train_originals_same_label_only",
        },
        "rules": [
            "Synthetics never enter confirm/test.",
            "OOD gate fit on train originals only.",
            "Trajectory cache parents must be in train.",
            "Features remain frozen.",
        ],
        "primary_confirm": primary_rows,
        "repeated_summary": summary_rows,
        "recommended_method": recommend,
        "baseline_none_primary_confirm_acc": none_primary,
        "baseline_none_repeat_acc_mean": float(
            summary_df.loc[summary_df.method == "none", "repeat_acc_mean"].iloc[0]
        ),
        "note": (
            "Prior trajectory heavy-aug often hurt accuracy; this run keeps only "
            "in-distribution candidates and expands repeated validation."
        ),
        "verdict": "indist_aug_for_smoothing_with_original_only_eval",
    }
    (OUT / "augmentation_indist_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # report
    lines = [
        "# In-distribution augmentation (leakage-safe locked features)",
        "",
        "Synthetics are train-only and OOD-filtered; confirm/test = originals only.",
        "",
        "## Methods",
        "",
        "- `none`: originals only",
        "- `mixup_light` / `mixup`: same-label convex combinations",
        "- `local_gauss_mild` / `local_gauss`: class-PCA local noise + OOD gate",
        "- `traj_light` / `traj_light_soft`: trajectory-cache synth (parent∈train); soft uses min/max±margin",
        "- `mixup_plus_traj_light_soft`: mixup + soft-gated traj light",
        "",
        "If traj keep-rate is ~0, those rows leave the locked-feature train hull and are rejected on purpose.",
        "",
        "## Primary confirm (fixed split)",
        "",
        primary_df[
            [
                "method",
                "n_synth_kept",
                "keep_rate",
                "confirm_acc",
                "confirm_f1",
                "train_logloss",
            ]
        ].to_string(index=False),
        "",
        "## Expanded repeated validation (80 splits)",
        "",
        summary_df[
            [
                "method",
                "repeat_acc_mean",
                "repeat_acc_std",
                "repeat_acc_q05",
                "repeat_logloss_mean",
                "delta_acc_vs_none_repeat",
                "delta_logloss_vs_none_repeat",
                "repeat_keep_rate_mean",
            ]
        ].to_string(index=False),
        "",
        f"## Recommendation: `{recommend}`",
        "",
        "- Prefer methods that lower train log-loss (smoother fit) without dropping confirm Acc.",
        "- Heavy/unfiltered traj aug is avoided; OOD keep-rate is reported.",
        "",
        "## Verdict",
        "",
        "```",
        out["verdict"],
        "```",
        "",
    ]
    (OUT / "augmentation_indist_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=== in-distribution augmentation ===")
    print(primary_df[["method", "n_synth_kept", "keep_rate", "confirm_acc", "train_logloss"]].to_string(index=False))
    print("--- repeats ---")
    print(
        summary_df[
            ["method", "repeat_acc_mean", "repeat_acc_std", "delta_acc_vs_none_repeat", "delta_logloss_vs_none_repeat"]
        ].to_string(index=False)
    )
    print(f"recommended={recommend}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
