#!/usr/bin/env python3
"""Robustness checks for locked5 vs locked5+strict3 across models and data variants.

No feature reselection. Features frozen in LOCKED_PLUS_STRICT3.json.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
PLUS = ROOT / "ml" / "frozen_protocol" / "LOCKED_PLUS_STRICT3.json"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "locked_plus_strict3_robustness"
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42


def imputer_scaler_clf(clf) -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", clf),
        ]
    )


def model_zoo(seed: int = RANDOM_STATE) -> dict[str, Pipeline]:
    return {
        "logreg_bal": imputer_scaler_clf(
            LogisticRegression(
                C=1.0, max_iter=5000, class_weight="balanced", random_state=seed
            )
        ),
        "logreg_C0.1": imputer_scaler_clf(
            LogisticRegression(
                C=0.1, max_iter=5000, class_weight="balanced", random_state=seed
            )
        ),
        "linear_svc": imputer_scaler_clf(
            LinearSVC(C=1.0, class_weight="balanced", max_iter=10000, random_state=seed, dual="auto")
        ),
        "ridge": imputer_scaler_clf(RidgeClassifier(alpha=1.0, class_weight="balanced")),
        "rf": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=4,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "extratrees": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=200,
                        max_depth=4,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "gbdt": Pipeline(
            [
                ("imp", SimpleImputer(strategy="median")),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=100,
                        max_depth=2,
                        learning_rate=0.05,
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "knn3": imputer_scaler_clf(KNeighborsClassifier(n_neighbors=3)),
        "gaussian_nb": imputer_scaler_clf(GaussianNB()),
    }


def fit_predict(model: Pipeline, Xtr, ytr, Xte):
    m = model
    # clone via set params / re-init by reconstructing from named steps is hard;
    # use sklearn clone
    from sklearn.base import clone

    m = clone(model)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def eval_split(model, X, y, tr, te) -> dict:
    pred = fit_predict(model, X[tr], y[tr], X[te])
    return {
        "acc": float(accuracy_score(y[te], pred)),
        "f1": float(f1_score(y[te], pred, zero_division=0)),
    }


def loo_acc(model, X, y) -> float:
    pred = np.zeros(len(y), int)
    for tr, te in LeaveOneOut().split(X):
        pred[te] = fit_predict(model, X[tr], y[tr], X[te])
    return float(accuracy_score(y, pred))


def cv5_acc(model, X, y, seed=RANDOM_STATE) -> float:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    pred = np.zeros(len(y), int)
    for tr, te in cv.split(X, y):
        pred[te] = fit_predict(model, X[tr], y[tr], X[te])
    return float(accuracy_score(y, pred))


def add_gaussian_noise(X, rng, scale=0.05):
    Xn = X.copy().astype(float)
    # scale noise by column std after median impute
    for j in range(Xn.shape[1]):
        col = Xn[:, j]
        m = np.isfinite(col)
        fill = np.nanmedian(col[m]) if m.any() else 0.0
        col = np.where(m, col, fill)
        s = float(np.std(col))
        Xn[:, j] = col + rng.normal(0.0, scale * (s if s > 1e-12 else 1.0), size=len(col))
    return Xn


def local_gauss_aug(Xtr, ytr, rng, n_per=2, scale=0.05):
    """Mild train-only local Gaussian synthetics."""
    Xs, ys = [Xtr], [ytr]
    for _ in range(n_per):
        Xs.append(add_gaussian_noise(Xtr, rng, scale=scale))
        ys.append(ytr.copy())
    return np.vstack(Xs), np.concatenate(ys)


def load_frames():
    plus = json.loads(PLUS.read_text(encoding="utf-8"))
    locked = plus["base_features"]
    feats8 = plus["features"]
    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    split = pd.read_csv(SPLIT)
    df = existing.merge(novel.drop(columns=["label"]), on="episode", how="inner")
    df = df.merge(split[["episode", "split"]], on="episode", how="inner")
    y = df["label"].to_numpy(int)
    explore = (df["split"] == "explore").to_numpy()
    confirm = ~explore
    return df, y, explore, confirm, locked, feats8, plus


def main() -> None:
    df, y, explore, confirm, locked, feats8, plus = load_frames()
    X5 = df[locked].to_numpy(float)
    X8 = df[feats8].to_numpy(float)
    sets = {"locked5": X5, "plus3": X8}

    rows = []
    models = model_zoo()

    # --- A) frozen explore/confirm, all models ---
    print("A) explore/confirm across models...")
    for mname, model in models.items():
        for sname, X in sets.items():
            ev = eval_split(model, X, y, np.where(explore)[0], np.where(confirm)[0])
            rows.append(
                {
                    "axis": "model",
                    "variant": "explore_confirm_frozen",
                    "model": mname,
                    "feature_set": sname,
                    "acc": ev["acc"],
                    "f1": ev["f1"],
                    "n_train": int(explore.sum()),
                    "n_test": int(confirm.sum()),
                }
            )
            print(f"  {mname:12s} {sname:8s} confirm_acc={ev['acc']:.3f}")

    # --- B) LOO / CV5 all models ---
    print("B) LOO + CV5...")
    for mname, model in models.items():
        for sname, X in sets.items():
            a_loo = loo_acc(model, X, y)
            a_cv = cv5_acc(model, X, y)
            rows.append(
                {
                    "axis": "model",
                    "variant": "loo",
                    "model": mname,
                    "feature_set": sname,
                    "acc": a_loo,
                    "f1": np.nan,
                    "n_train": len(y) - 1,
                    "n_test": 1,
                }
            )
            rows.append(
                {
                    "axis": "model",
                    "variant": "cv5",
                    "model": mname,
                    "feature_set": sname,
                    "acc": a_cv,
                    "f1": np.nan,
                    "n_train": int(0.8 * len(y)),
                    "n_test": int(0.2 * len(y)),
                }
            )
            print(f"  {mname:12s} {sname:8s} loo={a_loo:.3f} cv5={a_cv:.3f}")

    # --- C) data split seeds (train_size 0.65), logreg + rf + linear_svc ---
    print("C) random stratified splits (20 seeds)...")
    core_models = {k: models[k] for k in ("logreg_bal", "logreg_C0.1", "linear_svc", "rf", "ridge")}
    for seed in range(20):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=0.65, random_state=seed)
        tr, te = next(sss.split(np.zeros(len(y)), y))
        for mname, model in core_models.items():
            for sname, X in sets.items():
                ev = eval_split(model, X, y, tr, te)
                rows.append(
                    {
                        "axis": "data_split",
                        "variant": f"seed{seed}_ts65",
                        "model": mname,
                        "feature_set": sname,
                        "acc": ev["acc"],
                        "f1": ev["f1"],
                        "n_train": len(tr),
                        "n_test": len(te),
                        "seed": seed,
                    }
                )

    # --- D) train-size sweep ---
    print("D) train-size sweep...")
    for ts in (0.5, 0.65, 0.8):
        accs = {("locked5", m): [] for m in core_models}
        accs.update({("plus3", m): [] for m in core_models})
        sss = StratifiedShuffleSplit(n_splits=15, train_size=ts, random_state=RANDOM_STATE)
        for tr, te in sss.split(np.zeros(len(y)), y):
            for mname, model in core_models.items():
                for sname, X in sets.items():
                    ev = eval_split(model, X, y, tr, te)
                    rows.append(
                        {
                            "axis": "train_size",
                            "variant": f"ts{ts}",
                            "model": mname,
                            "feature_set": sname,
                            "acc": ev["acc"],
                            "f1": ev["f1"],
                            "n_train": len(tr),
                            "n_test": len(te),
                            "train_size": ts,
                        }
                    )

    # --- E) feature noise on test / train ---
    print("E) Gaussian feature noise...")
    rng = np.random.default_rng(RANDOM_STATE)
    for scale in (0.02, 0.05, 0.10):
        for trial in range(15):
            sss = StratifiedShuffleSplit(n_splits=1, train_size=0.65, random_state=1000 + trial)
            tr, te = next(sss.split(np.zeros(len(y)), y))
            for sname, X in sets.items():
                Xn = add_gaussian_noise(X, rng, scale=scale)
                for mname in ("logreg_bal", "rf", "linear_svc"):
                    # noise on full matrix then split (simulates measurement noise)
                    ev = eval_split(models[mname], Xn, y, tr, te)
                    rows.append(
                        {
                            "axis": "noise",
                            "variant": f"noise{scale}",
                            "model": mname,
                            "feature_set": sname,
                            "acc": ev["acc"],
                            "f1": ev["f1"],
                            "n_train": len(tr),
                            "n_test": len(te),
                            "noise_scale": scale,
                            "trial": trial,
                        }
                    )

    # --- F) train-only local gaussian augmentation ---
    print("F) train-only local_gauss augmentation...")
    for trial in range(15):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=0.65, random_state=2000 + trial)
        tr, te = next(sss.split(np.zeros(len(y)), y))
        for sname, X in sets.items():
            for scale in (0.03, 0.05):
                Xtr_aug, ytr_aug = local_gauss_aug(X[tr], y[tr], rng, n_per=2, scale=scale)
                for mname in ("logreg_bal", "logreg_C0.1", "rf"):
                    pred = fit_predict(models[mname], Xtr_aug, ytr_aug, X[te])
                    rows.append(
                        {
                            "axis": "augmentation",
                            "variant": f"local_gauss_{scale}",
                            "model": mname,
                            "feature_set": sname,
                            "acc": float(accuracy_score(y[te], pred)),
                            "f1": float(f1_score(y[te], pred, zero_division=0)),
                            "n_train": len(ytr_aug),
                            "n_test": len(te),
                            "noise_scale": scale,
                            "trial": trial,
                        }
                    )

    # --- G) class-balance subsample (undersample majority each trial) ---
    print("G) balanced undersample train...")
    for trial in range(15):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=0.7, random_state=3000 + trial)
        tr, te = next(sss.split(np.zeros(len(y)), y))
        ytr = y[tr]
        # undersample majority in train
        rng_t = np.random.default_rng(4000 + trial)
        i0 = tr[ytr == 0]
        i1 = tr[ytr == 1]
        n = min(len(i0), len(i1))
        tr_bal = np.concatenate(
            [rng_t.choice(i0, n, replace=False), rng_t.choice(i1, n, replace=False)]
        )
        rng_t.shuffle(tr_bal)
        for sname, X in sets.items():
            for mname in ("logreg_bal", "rf", "linear_svc"):
                ev = eval_split(models[mname], X, y, tr_bal, te)
                rows.append(
                    {
                        "axis": "balance",
                        "variant": "undersample_train",
                        "model": mname,
                        "feature_set": sname,
                        "acc": ev["acc"],
                        "f1": ev["f1"],
                        "n_train": len(tr_bal),
                        "n_test": len(te),
                        "trial": trial,
                    }
                )

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "robustness_raw_results.csv", index=False)

    # Summaries: plus - locked delta by axis/model/variant
    def pivot_delta(sub: pd.DataFrame) -> pd.DataFrame:
        if sub.empty:
            return pd.DataFrame()
        gcols = [c for c in ("axis", "variant", "model", "seed", "train_size", "noise_scale", "trial") if c in sub.columns]
        # mean acc per feature set
        wide = (
            sub.groupby(gcols + ["feature_set"], dropna=False)["acc"]
            .mean()
            .unstack("feature_set")
        )
        if "locked5" in wide.columns and "plus3" in wide.columns:
            wide["delta_plus_minus_locked"] = wide["plus3"] - wide["locked5"]
        return wide.reset_index()

    # Aggregate mean±std for key slices
    summary_rows = []
    for axis, sub in res.groupby("axis"):
        for (variant, model), g in sub.groupby(["variant", "model"]):
            for fs, gg in g.groupby("feature_set"):
                summary_rows.append(
                    {
                        "axis": axis,
                        "variant": variant,
                        "model": model,
                        "feature_set": fs,
                        "acc_mean": float(gg["acc"].mean()),
                        "acc_std": float(gg["acc"].std(ddof=0)),
                        "n": int(len(gg)),
                    }
                )
    summ = pd.DataFrame(summary_rows)
    summ.to_csv(OUT / "robustness_summary_by_cell.csv", index=False)

    # Head-to-head: for each axis/model, mean delta
    h2h = []
    for axis, sub in res.groupby("axis"):
        for model, g in sub.groupby("model"):
            # pair by matching variant+trial/seed when present
            keys = [c for c in ("variant", "seed", "trial", "train_size", "noise_scale") if c in g.columns]
            a = g[g.feature_set == "locked5"].set_index(keys)["acc"]
            b = g[g.feature_set == "plus3"].set_index(keys)["acc"]
            common = a.index.intersection(b.index)
            if len(common) == 0:
                continue
            d = (b.loc[common] - a.loc[common]).to_numpy(float)
            h2h.append(
                {
                    "axis": axis,
                    "model": model,
                    "n_pairs": int(len(d)),
                    "locked_acc_mean": float(a.loc[common].mean()),
                    "plus_acc_mean": float(b.loc[common].mean()),
                    "delta_mean": float(d.mean()),
                    "delta_std": float(d.std(ddof=0)),
                    "frac_plus_better": float(np.mean(d > 0)),
                    "frac_plus_ge": float(np.mean(d >= 0)),
                }
            )
    h2h_df = pd.DataFrame(h2h).sort_values(["axis", "delta_mean"], ascending=[True, False])
    h2h_df.to_csv(OUT / "robustness_head_to_head.csv", index=False)

    # Overall win rate
    overall = {
        "n_models_confirm_plus_ge_locked": int(
            (
                summ[(summ.axis == "model") & (summ.variant == "explore_confirm_frozen")]
                .pivot_table(index="model", columns="feature_set", values="acc_mean")
                .assign(ge=lambda d: d["plus3"] >= d["locked5"])["ge"]
                .sum()
            )
        ),
        "n_models_confirm": int(
            summ[(summ.axis == "model") & (summ.variant == "explore_confirm_frozen")]["model"].nunique()
        ),
        "mean_delta_by_axis": h2h_df.groupby("axis")["delta_mean"].mean().to_dict(),
        "axes_where_plus_mean_delta_positive": h2h_df.groupby("axis")["delta_mean"]
        .mean()
        .ge(0)
        .to_dict(),
    }

    # Confirm table
    conf = summ[(summ.axis == "model") & (summ.variant == "explore_confirm_frozen")].copy()
    conf_p = conf.pivot(index="model", columns="feature_set", values="acc_mean")
    conf_p["delta"] = conf_p["plus3"] - conf_p["locked5"]
    conf_p = conf_p.sort_values("delta", ascending=False)

    loo_p = (
        summ[(summ.axis == "model") & (summ.variant == "loo")]
        .pivot(index="model", columns="feature_set", values="acc_mean")
        .assign(delta=lambda d: d["plus3"] - d["locked5"])
        .sort_values("delta", ascending=False)
    )

    verdict = (
        "plus3_robustly_helps_or_ties_across_models_and_data_variants"
        if (
            float(h2h_df["delta_mean"].mean()) >= 0
            and float((h2h_df["delta_mean"] >= -0.01).mean()) >= 0.8
        )
        else "plus3_mixed_across_settings"
    )
    payload = {
        "protocol": "locked5_plus_strict3_robustness_v1",
        "features_plus": feats8,
        "models": list(models.keys()),
        "overall": overall,
        "verdict": verdict,
        "confirm_by_model": conf_p.reset_index().to_dict(orient="records"),
        "loo_by_model": loo_p.reset_index().to_dict(orient="records"),
        "head_to_head_mean_delta": h2h_df.to_dict(orient="records"),
    }
    (OUT / "robustness_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    # confirm deltas
    axes[0, 0].barh(conf_p.index[::-1], conf_p["delta"][::-1], color="#2ca02c")
    axes[0, 0].axvline(0, color="#333")
    axes[0, 0].set_title("Confirm ΔAcc (plus−locked) by model")
    # loo deltas
    axes[0, 1].barh(loo_p.index[::-1], loo_p["delta"][::-1], color="#4c78a8")
    axes[0, 1].axvline(0, color="#333")
    axes[0, 1].set_title("LOO ΔAcc by model")
    # head-to-head by axis for logreg
    sub = h2h_df[h2h_df.model == "logreg_bal"]
    if len(sub):
        axes[1, 0].barh(sub["axis"][::-1], sub["delta_mean"][::-1], color="#ff7f0e")
        axes[1, 0].axvline(0, color="#333")
        axes[1, 0].set_title("logreg_bal mean ΔAcc by data axis")
    # noise curve (variant like noise0.05)
    noise = summ[summ.axis == "noise"].copy()
    noise["noise_scale"] = noise["variant"].str.replace("noise", "", regex=False).astype(float)
    noise = (
        noise.groupby(["noise_scale", "feature_set", "model"])["acc_mean"].mean().reset_index()
    )
    for fs, style in (("locked5", "--"), ("plus3", "-")):
        for mname, color in (("logreg_bal", "#2f6fed"), ("rf", "#2ca02c")):
            s = noise[(noise.feature_set == fs) & (noise.model == mname)].sort_values("noise_scale")
            if len(s):
                axes[1, 1].plot(
                    s["noise_scale"],
                    s["acc_mean"],
                    style,
                    color=color,
                    label=f"{fs}/{mname}",
                )
    axes[1, 1].set_xlabel("noise scale")
    axes[1, 1].set_ylabel("acc")
    axes[1, 1].set_title("Noise robustness")
    axes[1, 1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "robustness_overview.png", dpi=140)
    plt.close(fig)

    lines = [
        "# Robustness: locked5 vs +strict3 (models × data variants)",
        "",
        "Frozen features from `LOCKED_PLUS_STRICT3.json`. No reselection.",
        "",
        f"## Verdict: **{verdict}**",
        "",
        "## Models on frozen explore/confirm",
        "",
        "```",
        conf_p.round(3).to_string(),
        "```",
        "",
        "## LOO by model",
        "",
        "```",
        loo_p.round(3).to_string(),
        "```",
        "",
        "## Head-to-head mean ΔAcc (plus−locked)",
        "",
        "```",
        h2h_df.round(3).to_string(index=False),
        "```",
        "",
        "## Axes covered",
        "",
        "- Models: LogReg (C=1,0.1), LinearSVC, Ridge, RF, ExtraTrees, GBDT, KNN, GaussianNB",
        "- Data: frozen explore/confirm, LOO, CV5, 20 random splits, train-size {0.5,0.65,0.8},",
        "  feature noise, train-only local-gauss aug, balanced undersample train",
        "",
        "Artifacts: `robustness_raw_results.csv`, `robustness_head_to_head.csv`, `robustness_overview.png`",
        "",
    ]
    (OUT / "robustness_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=== robustness done ===")
    print(conf_p.round(3).to_string())
    print(h2h_df.groupby("axis")["delta_mean"].mean().round(3).to_string())
    print("verdict:", verdict)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
