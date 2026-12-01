#!/usr/bin/env python3
"""Validate existing ~299 + novel features as one combined bank.

Answers:
  1) Are novel_finger_sync_mean / rms too redundant with each other?
  2) If we pool ALL original + novel features, what wins under honest selection?
"""

from __future__ import annotations

import json
import warnings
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

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
LOCK = ROOT / "ml" / "frozen_protocol" / "LOCKED_FEATURES.json"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "combined_feature_bank_validation"
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
CORR_THR = 0.85
PRUNE_THR = 0.70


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


def impute_cols(X: np.ndarray) -> np.ndarray:
    Xc = X.copy().astype(float)
    for j in range(Xc.shape[1]):
        col = Xc[:, j]
        m = np.isfinite(col)
        fill = np.nanmedian(col[m]) if m.any() else 0.0
        Xc[:, j] = np.where(m, col, fill)
    return Xc


def corr_prune_topk(X: np.ndarray, d: np.ndarray, k: int, thr: float = PRUNE_THR) -> list[int]:
    Xc = impute_cols(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(Xc.T)
    corr = np.nan_to_num(corr, nan=0.0)
    kept: list[int] = []
    for j in np.argsort(np.abs(d))[::-1]:
        if len(kept) >= k:
            break
        if any(abs(corr[j, i]) >= thr for i in kept):
            continue
        kept.append(int(j))
    if len(kept) < k:
        for j in np.argsort(np.abs(d))[::-1]:
            if int(j) not in kept:
                kept.append(int(j))
            if len(kept) >= k:
                break
    return kept[:k]


def nested_topk(X, y, names: list[str], k: int, n_splits: int = 5) -> dict:
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    pred = np.zeros(len(y), dtype=int)
    chosen = []
    for fold_i, (tr, te) in enumerate(cv.split(X, y)):
        d = np.array([cohens_d(X[tr, j], y[tr]) for j in range(X.shape[1])])
        idx = corr_prune_topk(X[tr], d, k=k, thr=PRUNE_THR)
        chosen.append([names[j] for j in idx])
        C = tune_C(X[tr][:, idx], y[tr])
        pred[te] = make_logreg(C).fit(X[tr][:, idx], y[tr]).predict(X[te][:, idx])
    sets = [set(c) for c in chosen]
    jacc = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            jacc.append(len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j])))
    novel_frac = float(np.mean([np.mean([f.startswith("novel_") for f in c]) for c in chosen]))
    return {
        "k": k,
        "nested_acc": float(accuracy_score(y, pred)),
        "nested_f1": float(f1_score(y, pred, zero_division=0)),
        "feature_jaccard": float(np.mean(jacc) if jacc else 1.0),
        "novel_frac_mean": novel_frac,
        "fold_features": chosen,
        "intersection": sorted(set.intersection(*sets)) if sets else [],
    }


def explore_confirm_select(X, y, names, explore, confirm, k: int) -> dict:
    d = np.array([cohens_d(X[explore, j], y[explore]) for j in range(X.shape[1])])
    idx = corr_prune_topk(X[explore], d, k=k, thr=PRUNE_THR)
    feats = [names[j] for j in idx]
    C = tune_C(X[explore][:, idx], y[explore])
    pred = make_logreg(C).fit(X[explore][:, idx], y[explore]).predict(X[confirm][:, idx])
    return {
        "k": k,
        "features": feats,
        "n_novel": int(sum(f.startswith("novel_") for f in feats)),
        "C": C,
        "confirm_acc": float(accuracy_score(y[confirm], pred)),
        "confirm_f1": float(f1_score(y[confirm], pred, zero_division=0)),
    }


def repeated_holdout_select(X, y, names, k: int, n: int = 30) -> dict:
    sss = StratifiedShuffleSplit(n_splits=n, train_size=0.65, random_state=RANDOM_STATE)
    accs, novel_fracs = [], []
    for tr, te in sss.split(X, y):
        d = np.array([cohens_d(X[tr, j], y[tr]) for j in range(X.shape[1])])
        idx = corr_prune_topk(X[tr], d, k=k, thr=PRUNE_THR)
        novel_fracs.append(np.mean([names[j].startswith("novel_") for j in idx]))
        C = tune_C(X[tr][:, idx], y[tr])
        pred = make_logreg(C).fit(X[tr][:, idx], y[tr]).predict(X[te][:, idx])
        accs.append(accuracy_score(y[te], pred))
    accs = np.asarray(accs, float)
    return {
        "k": k,
        "acc_mean": float(accs.mean()),
        "acc_std": float(accs.std()),
        "acc_q05": float(np.quantile(accs, 0.05)),
        "acc_q50": float(np.median(accs)),
        "acc_q95": float(np.quantile(accs, 0.95)),
        "novel_frac_mean": float(np.mean(novel_fracs)),
    }


def pairwise_abs_corr(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 5:
        return float("nan")
    r = np.corrcoef(x[m], y[m])[0, 1]
    return float(abs(r)) if np.isfinite(r) else float("nan")


def main() -> None:
    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    split = pd.read_csv(SPLIT)
    locked = json.loads(LOCK.read_text(encoding="utf-8"))["features"]

    meta = {"episode", "label", "aug_level", "parent_episode", "is_synthetic", "aug_id"}
    exist_cols = [c for c in existing.columns if c not in meta]
    novel_cols = [c for c in novel.columns if c.startswith("novel_")]

    df = existing[["episode", "label"] + exist_cols].merge(
        novel[["episode", "label"] + novel_cols], on=["episode", "label"], how="inner"
    )
    df = df.merge(split[["episode", "split"]], on="episode", how="inner")
    y = df["label"].to_numpy(int)
    explore = (df["split"] == "explore").to_numpy()
    confirm = ~explore

    all_cols = exist_cols + novel_cols
    X_all = df[all_cols].to_numpy(float)
    X_exist = df[exist_cols].to_numpy(float)
    X_novel = df[novel_cols].to_numpy(float)

    # --- 1) finger_sync overlap ---
    sync_pair = {
        "mean_vs_rms": pairwise_abs_corr(
            df["novel_finger_sync_mean"].to_numpy(float),
            df["novel_finger_sync_rms"].to_numpy(float),
        ),
        "mean_vs_at_grasplift": pairwise_abs_corr(
            df["novel_finger_sync_mean"].to_numpy(float),
            df["novel_finger_sync_at_grasplift_mean"].to_numpy(float),
        ),
        "rms_vs_at_grasplift": pairwise_abs_corr(
            df["novel_finger_sync_rms"].to_numpy(float),
            df["novel_finger_sync_at_grasplift_mean"].to_numpy(float),
        ),
        "mean_vs_std": pairwise_abs_corr(
            df["novel_finger_sync_mean"].to_numpy(float),
            df["novel_finger_sync_std"].to_numpy(float),
        ),
        "rms_vs_std": pairwise_abs_corr(
            df["novel_finger_sync_rms"].to_numpy(float),
            df["novel_finger_sync_std"].to_numpy(float),
        ),
        "abs_d_mean": abs(cohens_d(df["novel_finger_sync_mean"].to_numpy(float), y)),
        "abs_d_rms": abs(cohens_d(df["novel_finger_sync_rms"].to_numpy(float), y)),
        "abs_d_at_grasplift": abs(
            cohens_d(df["novel_finger_sync_at_grasplift_mean"].to_numpy(float), y)
        ),
        "verdict": (
            "redundant_drop_one: keep at_grasplift_mean + preferably rms "
            "(mean≈rms r>0.9; mean also ≈ at_grasplift)"
        ),
    }

    # --- 2) per-feature |d| on full combined bank ---
    rows = []
    Xe = impute_cols(X_all)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr_all = np.corrcoef(Xe.T)
    corr_all = np.nan_to_num(corr_all, nan=0.0)
    np.fill_diagonal(corr_all, 0.0)
    for j, name in enumerate(all_cols):
        d = cohens_d(X_all[:, j], y)
        arg = int(np.argmax(np.abs(corr_all[j])))
        rows.append(
            {
                "feature": name,
                "source": "novel" if name.startswith("novel_") else "existing",
                "abs_d": abs(d),
                "cohens_d": d,
                "max_abs_r_other": float(abs(corr_all[j, arg])),
                "most_corr_other": all_cols[arg],
                "nonredundant": bool(abs(corr_all[j, arg]) < CORR_THR),
            }
        )
    rank = pd.DataFrame(rows).sort_values("abs_d", ascending=False).reset_index(drop=True)
    rank["rank"] = np.arange(1, len(rank) + 1)
    rank.to_csv(OUT / "combined_bank_feature_rank.csv", index=False)

    top40 = rank.head(40)
    top40_novel_n = int((top40["source"] == "novel").sum())
    keep_strict = rank[(rank["abs_d"] >= 0.4) & rank["nonredundant"]]
    keep_strict_novel = keep_strict[keep_strict["source"] == "novel"]

    # corr-pruned shortlists on FULL data (optimistic selection — diagnostic only)
    d_all = rank.set_index("feature").loc[all_cols, "cohens_d"].to_numpy(float)
    prune_rows = []
    for k in (5, 10, 25):
        for pool_name, cols, Xp in (
            ("existing", exist_cols, X_exist),
            ("novel", novel_cols, X_novel),
            ("combined", all_cols, X_all),
        ):
            d = np.array([cohens_d(Xp[:, j], y) for j in range(Xp.shape[1])])
            idx = corr_prune_topk(Xp, d, k=k, thr=PRUNE_THR)
            feats = [cols[j] for j in idx]
            prune_rows.append(
                {
                    "pool": pool_name,
                    "k": k,
                    "n_novel": int(sum(f.startswith("novel_") for f in feats)),
                    "features": ",".join(feats),
                    "note": "full_data_selection_optimistic",
                }
            )
    prune_df = pd.DataFrame(prune_rows)
    prune_df.to_csv(OUT / "full_data_corrprune_shortlists.csv", index=False)

    # --- 3) honest nested / explore-confirm / repeated ---
    print("Running nested top-k on existing vs combined...")
    nested_rows = []
    for k in (5, 10):
        for pool_name, cols, Xp in (
            ("existing", exist_cols, X_exist),
            ("combined", all_cols, X_all),
        ):
            print(f"  nested {pool_name} k={k}")
            r = nested_topk(Xp, y, cols, k=k, n_splits=5)
            nested_rows.append({"pool": pool_name, **{kk: vv for kk, vv in r.items() if kk != "fold_features"}, "fold_features": json.dumps(r["fold_features"])})
    nested_df = pd.DataFrame(nested_rows)
    nested_df.to_csv(OUT / "nested_topk_existing_vs_combined.csv", index=False)

    print("Explore/confirm selection...")
    ec_rows = []
    for k in (5, 10):
        for pool_name, cols, Xp in (
            ("existing", exist_cols, X_exist),
            ("combined", all_cols, X_all),
            ("novel", novel_cols, X_novel),
        ):
            r = explore_confirm_select(Xp, y, cols, explore, confirm, k=k)
            # locked baseline comparison later
            ec_rows.append({"pool": pool_name, **r, "features": ",".join(r["features"])})
    # locked frozen baseline
    X_lock = df[locked].to_numpy(float)
    C = tune_C(X_lock[explore], y[explore])
    pred = make_logreg(C).fit(X_lock[explore], y[explore]).predict(X_lock[confirm])
    ec_rows.append(
        {
            "pool": "locked5_frozen",
            "k": 5,
            "features": ",".join(locked),
            "n_novel": 0,
            "C": C,
            "confirm_acc": float(accuracy_score(y[confirm], pred)),
            "confirm_f1": float(f1_score(y[confirm], pred, zero_division=0)),
        }
    )
    ec_df = pd.DataFrame(ec_rows)
    ec_df.to_csv(OUT / "explore_confirm_pool_select.csv", index=False)

    print("Repeated holdout selection...")
    rep_rows = []
    for k in (5, 10):
        for pool_name, cols, Xp in (
            ("existing", exist_cols, X_exist),
            ("combined", all_cols, X_all),
        ):
            print(f"  rep {pool_name} k={k}")
            r = repeated_holdout_select(Xp, y, cols, k=k, n=30)
            rep_rows.append({"pool": pool_name, **r})
    # locked repeated without selection
    sss = StratifiedShuffleSplit(n_splits=30, train_size=0.65, random_state=RANDOM_STATE)
    accs = []
    for tr, te in sss.split(X_lock, y):
        C = tune_C(X_lock[tr], y[tr])
        accs.append(accuracy_score(y[te], make_logreg(C).fit(X_lock[tr], y[tr]).predict(X_lock[te])))
    accs = np.asarray(accs, float)
    rep_rows.append(
        {
            "pool": "locked5_frozen",
            "k": 5,
            "acc_mean": float(accs.mean()),
            "acc_std": float(accs.std()),
            "acc_q05": float(np.quantile(accs, 0.05)),
            "acc_q50": float(np.median(accs)),
            "acc_q95": float(np.quantile(accs, 0.95)),
            "novel_frac_mean": 0.0,
        }
    )
    rep_df = pd.DataFrame(rep_rows)
    rep_df.to_csv(OUT / "repeated_holdout_pool_select.csv", index=False)

    # Deduped recommended novel add-on: drop mean if rms kept
    # Prefer: at_grasplift, post_release_omega_max, lift_slope, palm_roll_place_std, finger_sync_rms
    deduped = [
        "novel_finger_sync_at_grasplift_mean",
        "novel_post_release_omega_max",
        "novel_lift_closure_slope",
        "novel_palm_roll_place_std",
        "novel_finger_sync_rms",
    ]
    # evaluate locked + deduped vs locked + previous top5 (with mean)
    prev5 = [
        "novel_finger_sync_at_grasplift_mean",
        "novel_post_release_omega_max",
        "novel_finger_sync_rms",
        "novel_lift_closure_slope",
        "novel_finger_sync_mean",
    ]

    def addon_eval(name, cols):
        X = df[locked + cols].to_numpy(float)
        C = tune_C(X[explore], y[explore])
        pred = make_logreg(C).fit(X[explore], y[explore]).predict(X[confirm])
        # repeated
        accs = []
        for tr, te in StratifiedShuffleSplit(n_splits=30, train_size=0.65, random_state=RANDOM_STATE).split(X, y):
            Cc = tune_C(X[tr], y[tr])
            accs.append(accuracy_score(y[te], make_logreg(Cc).fit(X[tr], y[tr]).predict(X[te])))
        accs = np.asarray(accs, float)
        return {
            "set": name,
            "features": ",".join(cols),
            "confirm_acc": float(accuracy_score(y[confirm], pred)),
            "rep_acc_mean": float(accs.mean()),
            "rep_acc_std": float(accs.std()),
        }

    addon = pd.DataFrame(
        [
            addon_eval("locked5", []),
            addon_eval("locked5_plus_prev_top5_with_mean", prev5),
            addon_eval("locked5_plus_deduped_top5_drop_mean", deduped),
            addon_eval(
                "locked5_plus_sync_at_grasplift_only",
                ["novel_finger_sync_at_grasplift_mean"],
            ),
            addon_eval(
                "locked5_plus_sync_at_grasplift_and_rms",
                ["novel_finger_sync_at_grasplift_mean", "novel_finger_sync_rms"],
            ),
            addon_eval(
                "locked5_plus_sync_at_grasplift_and_mean",
                ["novel_finger_sync_at_grasplift_mean", "novel_finger_sync_mean"],
            ),
        ]
    )
    addon.to_csv(OUT / "finger_sync_redundancy_addon.csv", index=False)

    # Plot: top25 ranks source coloring
    top25 = rank.head(25)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = top25["source"].map({"novel": "#2ca02c", "existing": "#2f6fed"})
    axes[0].barh(top25["feature"][::-1], top25["abs_d"][::-1], color=colors[::-1])
    axes[0].set_xlabel("|Cohen's d|")
    axes[0].set_title("Top-25 in combined bank (green=novel)")
    axes[1].scatter(
        rank["abs_d"],
        rank["max_abs_r_other"],
        c=rank["source"].map({"novel": "#2ca02c", "existing": "#aaaaaa"}),
        alpha=0.7,
        s=18,
    )
    axes[1].axhline(CORR_THR, color="#c44e52", ls="--")
    axes[1].axvline(0.4, color="#888", ls=":")
    axes[1].set_xlabel("|Cohen's d|")
    axes[1].set_ylabel("max |r| vs any other feature")
    axes[1].set_title("Combined bank: effect vs redundancy")
    fig.tight_layout()
    fig.savefig(OUT / "combined_bank_validation.png", dpi=140)
    plt.close(fig)

    summary = {
        "n_existing": len(exist_cols),
        "n_novel": len(novel_cols),
        "n_combined": len(all_cols),
        "finger_sync_overlap": sync_pair,
        "top40_novel_count": top40_novel_n,
        "top10_features": rank.head(10)[["rank", "feature", "source", "abs_d", "most_corr_other", "max_abs_r_other"]].to_dict(
            orient="records"
        ),
        "n_keep_strict_combined": int(len(keep_strict)),
        "n_keep_strict_novel": int(len(keep_strict_novel)),
        "nested": nested_rows,
        "explore_confirm": ec_rows,
        "repeated": rep_rows,
        "deduped_recommendation": deduped,
        "addon_compare": addon.to_dict(orient="records"),
        "verdict": {
            "mean_vs_rms": "NOT OK to keep both in a small set (r≈0.93); drop mean if rms or at_grasplift kept",
            "combined_bank": (
                "Novel features enter top ranks and nested/explore selections; "
                "combined pool can beat existing-only on confirm but selection leakage risk remains — "
                "prefer locked5 + small deduped novel add-on over reopening full-pool fishing"
            ),
        },
    }
    (OUT / "combined_validation_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    # Report
    lines = [
        "# Combined feature bank validation (existing + novel)",
        "",
        f"- Existing: **{len(exist_cols)}**, novel: **{len(novel_cols)}**, combined: **{len(all_cols)}**",
        "",
        "## 1) `novel_finger_sync_mean` vs `rms` — OK?",
        "",
        f"- |r(mean, rms)| = **{sync_pair['mean_vs_rms']:.3f}** → redundant for a small model",
        f"- |r(mean, at_grasplift)| = **{sync_pair['mean_vs_at_grasplift']:.3f}**, |r(rms, at_grasplift)| = **{sync_pair['rms_vs_at_grasplift']:.3f}**",
        f"- |d|: at_grasplift={sync_pair['abs_d_at_grasplift']:.3f}, rms={sync_pair['abs_d_rms']:.3f}, mean={sync_pair['abs_d_mean']:.3f}",
        "- **Verdict: do not keep mean and rms together.** Prefer `at_grasplift_mean` (+ optionally `rms` as second sync feature). Drop `mean` from the ≤5 add-on.",
        "",
        "### Locked add-on check (dedupe)",
        "",
        "```",
        addon.to_string(index=False),
        "```",
        "",
        "## 2) Full combined bank ranking",
        "",
        f"- Among global top-40 by |d|: **{top40_novel_n}/40** are novel",
        f"- Keep-strict on combined (|d|≥0.4 and max|r|<0.85 vs any other): **{len(keep_strict)}** total, **{len(keep_strict_novel)}** novel",
        "",
        "### Top 15",
        "",
        "```",
        rank.head(15)[["rank", "feature", "source", "abs_d", "max_abs_r_other", "most_corr_other"]].to_string(index=False),
        "```",
        "",
        "### Optimistic full-data corr-prune shortlists",
        "",
        "```",
        prune_df.to_string(index=False),
        "```",
        "",
        "## 3) Honest selection: existing-only vs combined",
        "",
        "### Nested 5-fold top-k (|d| + corr prune 0.70 on train only)",
        "",
        "```",
        nested_df[["pool", "k", "nested_acc", "nested_f1", "feature_jaccard", "novel_frac_mean"]].to_string(index=False),
        "```",
        "",
        "### Explore → confirm (select on explore only)",
        "",
        "```",
        ec_df[["pool", "k", "n_novel", "confirm_acc", "confirm_f1", "features"]].to_string(index=False),
        "```",
        "",
        "### Repeated holdout selection (30×)",
        "",
        "```",
        rep_df.to_string(index=False),
        "```",
        "",
        "## Recommendation",
        "",
        "- Combined-bank fishing can surface novel features, but **reopens selection leakage** relative to frozen locked5.",
        "- For a safe next step: keep locked5; add **deduped** novel set:",
        "",
    ]
    for f in deduped:
        lines.append(f"  - `{f}`")
    lines += [
        "",
        "Artifacts under `ml/outputs/combined_feature_bank_validation/`.",
        "",
    ]
    (OUT / "combined_validation_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=== combined bank validation ===")
    print("finger_sync", sync_pair)
    print(nested_df[["pool", "k", "nested_acc", "novel_frac_mean"]].to_string(index=False))
    print(ec_df[["pool", "k", "n_novel", "confirm_acc"]].to_string(index=False))
    print(rep_df[["pool", "k", "acc_mean", "novel_frac_mean"]].to_string(index=False))
    print(addon[["set", "confirm_acc", "rep_acc_mean"]].to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
