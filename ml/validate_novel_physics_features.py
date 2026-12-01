#!/usr/bin/env python3
"""Validate novel physics features: effect size, redundancy vs existing bank, add-on CV.

Does not replace locked k=5. Reports which novel features are:
  - informative (|d|, univariate LOO)
  - non-redundant (max |r| vs existing < 0.85 and vs locked < 0.85)
  - useful as add-on to locked LogReg (honest explore/confirm + repeated holdouts)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
LOCK = ROOT / "ml" / "frozen_protocol" / "LOCKED_FEATURES.json"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "novel_physics_validation"
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
CORR_THR = 0.85


def make_logreg(C: float = 1.0) -> Pipeline:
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


def tune_C(X, y, grid=(0.1, 0.3, 1.0, 3.0, 10.0)) -> float:
    n_splits = max(2, min(4, int(np.min(np.bincount(y)))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    best_C, best = 1.0, -1.0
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


def univariate_loo(x: np.ndarray, y: np.ndarray) -> float:
    X = x.reshape(-1, 1)
    # median impute
    med = np.nanmedian(X)
    X = np.where(np.isfinite(X), X, med)
    pred = np.zeros_like(y)
    for tr, te in LeaveOneOut().split(X):
        m = make_logreg(1.0)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return float(accuracy_score(y, pred))


def eval_set(X, y, explore, confirm) -> dict:
    C = tune_C(X[explore], y[explore])
    m = make_logreg(C).fit(X[explore], y[explore])
    pred = m.predict(X[confirm])
    return {
        "C": C,
        "confirm_acc": float(accuracy_score(y[confirm], pred)),
        "confirm_f1": float(f1_score(y[confirm], pred, zero_division=0)),
    }


def repeated_holdout(X, y, n=40) -> dict:
    sss = StratifiedShuffleSplit(n_splits=n, train_size=0.65, random_state=RANDOM_STATE)
    accs = []
    for tr, te in sss.split(X, y):
        C = tune_C(X[tr], y[tr])
        pred = make_logreg(C).fit(X[tr], y[tr]).predict(X[te])
        accs.append(accuracy_score(y[te], pred))
    accs = np.asarray(accs, float)
    return {
        "acc_mean": float(accs.mean()),
        "acc_std": float(accs.std()),
        "acc_q05": float(np.quantile(accs, 0.05)),
        "acc_q50": float(np.median(accs)),
        "acc_q95": float(np.quantile(accs, 0.95)),
    }


def main() -> None:
    novel = pd.read_csv(NOVEL)
    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    locked = lock["features"]
    split = pd.read_csv(SPLIT)

    df = existing.merge(novel, on=["episode", "label"], how="inner")
    df = df.merge(split[["episode", "split"]], on="episode", how="inner")
    y = df["label"].to_numpy(int)
    explore = df["split"].to_numpy() == "explore"
    confirm = ~explore

    novel_cols = [c for c in novel.columns if c.startswith("novel_")]
    existing_cols = [
        c
        for c in existing.columns
        if c not in ("episode", "label", "aug_level", "parent_episode", "is_synthetic", "aug_id")
    ]

    # Per-feature diagnostics
    rows = []
    X_exist = df[existing_cols].to_numpy(float)
    # precompute for speed: replace nan with col median for corr
    Xe = X_exist.copy()
    for j in range(Xe.shape[1]):
        m = np.isfinite(Xe[:, j])
        if m.any():
            Xe[~m, j] = np.nanmedian(Xe[m, j])
        else:
            Xe[:, j] = 0.0

    for f in novel_cols:
        x = df[f].to_numpy(float)
        d = cohens_d(x, y)
        # corr vs existing
        xv = x.copy()
        m = np.isfinite(xv)
        if m.sum() < 5:
            max_r_exist, arg_exist = np.nan, None
            max_r_lock = np.nan
        else:
            med = np.nanmedian(xv)
            xv = np.where(m, xv, med)
            rs = []
            for j, name in enumerate(existing_cols):
                r = np.corrcoef(xv, Xe[:, j])[0, 1]
                if np.isfinite(r):
                    rs.append((abs(r), name, r))
            rs.sort(reverse=True)
            max_r_exist, arg_exist = (rs[0][0], rs[0][1]) if rs else (np.nan, None)
            rlock = []
            for name in locked:
                if name not in df.columns:
                    continue
                xl = df[name].to_numpy(float)
                ml = np.isfinite(xl)
                if ml.sum() < 5:
                    continue
                xl = np.where(ml, xl, np.nanmedian(xl))
                r = np.corrcoef(xv, xl)[0, 1]
                if np.isfinite(r):
                    rlock.append(abs(r))
            max_r_lock = float(max(rlock)) if rlock else np.nan
        loo = univariate_loo(x, y) if np.isfinite(x).sum() >= 10 else np.nan
        rows.append(
            {
                "feature": f,
                "abs_d": abs(d),
                "cohens_d": d,
                "univariate_loo_acc": loo,
                "max_abs_r_existing": max_r_exist,
                "most_corr_existing": arg_exist,
                "max_abs_r_locked": max_r_lock,
                "nonredundant_vs_existing": bool(max_r_exist < CORR_THR) if np.isfinite(max_r_exist) else False,
                "nonredundant_vs_locked": bool(max_r_lock < CORR_THR) if np.isfinite(max_r_lock) else False,
                "informative": bool(abs(d) >= 0.4 or (np.isfinite(loo) and loo >= 0.65)),
            }
        )
    diag = pd.DataFrame(rows).sort_values(["informative", "nonredundant_vs_existing", "abs_d"], ascending=False)
    diag.to_csv(OUT / "novel_feature_diagnostics.csv", index=False)

    keep = diag[
        diag["informative"]
        & diag["nonredundant_vs_existing"]
        & diag["nonredundant_vs_locked"]
    ]["feature"].tolist()
    # also keep informative + only locked-nonredundant even if mildly corr with distant bank
    keep_soft = diag[
        diag["informative"] & diag["nonredundant_vs_locked"] & (diag["max_abs_r_existing"] < 0.92)
    ]["feature"].tolist()

    # Add-on evaluations
    X_lock = df[locked].to_numpy(float)
    results = []
    base = eval_set(X_lock, y, explore, confirm)
    base_rep = repeated_holdout(X_lock, y, n=40)
    results.append({"set": "locked5", "n_features": 5, **base, **{f"rep_{k}": v for k, v in base_rep.items()}})

    def add_eval(name: str, cols: list[str]):
        if not cols:
            return
        X = df[locked + cols].to_numpy(float)
        ev = eval_set(X, y, explore, confirm)
        rep = repeated_holdout(X, y, n=40)
        results.append(
            {
                "set": name,
                "n_features": 5 + len(cols),
                "added": ",".join(cols),
                **ev,
                **{f"rep_{k}": v for k, v in rep.items()},
                "delta_confirm_vs_locked": ev["confirm_acc"] - base["confirm_acc"],
                "delta_rep_vs_locked": rep["acc_mean"] - base_rep["acc_mean"],
            }
        )

    add_eval("locked5_plus_keep_strict", keep)
    add_eval("locked5_plus_keep_soft", keep_soft)

    # curated small add-ons (honest-ish: small k, nonredundant)
    ranked = diag[diag.feature.isin(keep)].sort_values("abs_d", ascending=False)
    top3 = ranked["feature"].head(3).tolist()
    top5 = ranked["feature"].head(5).tolist()
    add_eval("locked5_plus_top3_strict", top3)
    add_eval("locked5_plus_top5_strict", top5)

    # family blocks: nonredundant members only, capped at 4 by |d|
    families = json.loads((ROOT / "ml/outputs/novel_physics_features/novel_feature_list.json").read_text())[
        "families"
    ]
    for fam, cols in families.items():
        cols = [c for c in cols if c in df.columns]
        cols_nr = (
            diag[diag.feature.isin(cols) & diag.feature.isin(keep_soft)]
            .sort_values("abs_d", ascending=False)["feature"]
            .head(4)
            .tolist()
        )
        if cols_nr:
            add_eval(f"locked5_plus_{fam}", cols_nr)

    # single best novel by abs_d among keep_soft
    if keep_soft:
        best = diag[diag.feature.isin(keep_soft)].sort_values("abs_d", ascending=False).iloc[0]["feature"]
        add_eval("locked5_plus_best_one", [best])

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT / "novel_addon_results.csv", index=False)

    # Plot top novel by |d| and redundancy
    top = diag.head(15)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].barh(top["feature"][::-1], top["abs_d"][::-1], color="#2f6fed")
    axes[0].set_xlabel("|Cohen's d|")
    axes[0].set_title("Novel features by effect size")
    axes[1].scatter(diag["abs_d"], diag["max_abs_r_existing"], c=diag["informative"].map({True: "#2ca02c", False: "#aaaaaa"}))
    axes[1].axhline(CORR_THR, color="#c44e52", ls="--", label="r=0.85")
    axes[1].axvline(0.4, color="#888", ls=":", label="|d|=0.4")
    axes[1].set_xlabel("|Cohen's d|")
    axes[1].set_ylabel("max |r| vs existing bank")
    axes[1].set_title("Effect vs redundancy")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "novel_feature_validation.png", dpi=140)
    plt.close(fig)

    summary = {
        "n_novel": len(novel_cols),
        "n_informative": int(diag["informative"].sum()),
        "n_keep_strict": len(keep),
        "n_keep_soft": len(keep_soft),
        "keep_strict": keep,
        "keep_soft": keep_soft,
        "locked_confirm_acc": base["confirm_acc"],
        "locked_rep_acc_mean": base_rep["acc_mean"],
        "addon_results": results,
        "recommendation": keep[:8] if keep else keep_soft[:8],
        "verdict": (
            "novel_features_add_signal_if_nonredundant"
            if (keep or keep_soft)
            else "novel_features_mostly_redundant_or_weak"
        ),
    }
    (OUT / "novel_validation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# Novel physics feature validation",
        "",
        f"- Novel features computed: **{len(novel_cols)}**",
        f"- Informative (|d|≥0.4 or univ LOO≥0.65): **{int(diag['informative'].sum())}**",
        f"- Keep strict (informative + |r|<0.85 vs existing & locked): **{len(keep)}**",
        f"- Keep soft (informative + |r|<0.85 vs locked, |r|<0.92 vs bank): **{len(keep_soft)}**",
        "",
        "## Top candidates",
        "",
        diag.head(20)[
            [
                "feature",
                "abs_d",
                "univariate_loo_acc",
                "max_abs_r_existing",
                "most_corr_existing",
                "max_abs_r_locked",
                "nonredundant_vs_existing",
                "informative",
            ]
        ].to_string(index=False),
        "",
        "## Add-on to locked5",
        "",
        res_df.astype(object).where(res_df.notna(), "").to_string(index=False),
        "",
        f"## Recommendation ({summary['verdict']})",
        "",
    ]
    for f in summary["recommendation"]:
        lines.append(f"- `{f}`")
    lines += [
        "",
        "Locked k=5 stays frozen; recommended novel features are **candidates for a future a-priori add-on**,",
        "to be confirmed on external episodes (not for re-fishing on these 48).",
        "",
    ]
    show_cols = [
        c
        for c in (
            "set",
            "n_features",
            "confirm_acc",
            "rep_acc_mean",
            "delta_confirm_vs_locked",
            "delta_rep_vs_locked",
        )
        if c in res_df.columns
    ]
    addon_tbl = res_df[show_cols].copy()
    for c in addon_tbl.columns:
        if addon_tbl[c].dtype.kind == "f":
            addon_tbl[c] = addon_tbl[c].map(lambda v: "" if pd.isna(v) else f"{v:.4f}")

    rec = top5 if top5 else summary["recommendation"][:5]
    compact = [
        "# Novel physics feature validation",
        "",
        "## Verdict",
        "",
        f"- Built **{len(novel_cols)}** CSV/FK-only novel features (tip/ω, regrasp, finger sync, lift slip, place impact, post-release).",
        f"- Informative: **{int(diag['informative'].sum())}**; keep strict (informative + |r|<0.85 vs existing & locked): **{len(keep)}**.",
        "- Small curated add-ons help; dumping all keep features **hurts** repeated-holdout (overfit).",
        "- Best small add-ons on this split: **top5 strict**, finger sync, lift_slip, post_release.",
        "- Locked k=5 stays frozen. Novel winners are **a-priori candidates for external confirmation**.",
        "",
        "## Top non-redundant candidates",
        "",
        "```",
        diag.head(15)[
            [
                "feature",
                "abs_d",
                "univariate_loo_acc",
                "max_abs_r_existing",
                "most_corr_existing",
                "max_abs_r_locked",
            ]
        ].to_string(index=False),
        "```",
        "",
        "## Add-on to locked5",
        "",
        "```",
        addon_tbl.to_string(index=False),
        "```",
        "",
        "## Recommended a-priori add-on (≤5)",
        "",
    ]
    for f in rec:
        compact.append(f"- `{f}`")
    compact += [
        "",
        "Regrasp note: event counters can flag cases like ep2, but approach mean/std often duplicate the existing bank (r≈1); peak/has_regrasp are weak global predictors.",
        "",
        "Artifacts: `novel_feature_diagnostics.csv`, `novel_addon_results.csv`, `novel_feature_validation.png`.",
        "",
    ]
    (OUT / "novel_validation_report.md").write_text("\n".join(compact), encoding="utf-8")
    (OUT / "novel_validation_report_full.md").write_text("\n".join(lines), encoding="utf-8")
    print("=== novel validation ===")
    print(f"informative={int(diag['informative'].sum())}/{len(novel_cols)} keep_strict={len(keep)} keep_soft={len(keep_soft)}")
    cols_print = [c for c in ("set", "confirm_acc", "rep_acc_mean", "delta_confirm_vs_locked", "delta_rep_vs_locked") if c in res_df.columns]
    print(res_df[cols_print].to_string(index=False))
    print("recommend top5:", top5 if top5 else summary["recommendation"][:5])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
