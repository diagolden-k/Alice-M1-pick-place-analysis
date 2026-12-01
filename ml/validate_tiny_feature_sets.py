"""Validate tiny feature sets (k=3..5) for Alice pick-and-place.

Compares:
  A) Evidence-curated fixed shortlists (3/4/5)
  B) All subsets of stable9 with size k, ranked by LOO (selection-optimistic)
  C) Nested best-subset: each outer fold picks best k-subset on TRAIN only
  D) Nested top-|d| + corr-prune from pool40 with k=3..5

Protocols per set: stratified 5-fold, LOO, repeated TVT 60/20/20 (n=30),
permutation p (5-fold, n=100).
"""

from __future__ import annotations

import itertools
import json
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import (
    LeaveOneOut,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "outputs" / "tiny_feature_sets"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
POOLS = ROOT / "ml" / "outputs" / "expanded_physics_pool" / "pool_definitions.json"
STABLE = ROOT / "ml" / "outputs" / "stable_features_tvt" / "stable_feature_list.json"

RANDOM_STATE = 42
C = 1.0
N_TVT = 30
N_PERM = 80
KS = (3, 4, 5)


def make_pipe(C: float = C) -> Pipeline:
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


def cohens_d_abs(x: np.ndarray, y: np.ndarray) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    x1, x0 = x1[np.isfinite(x1)], x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return 0.0
    pooled = np.sqrt(
        ((len(x1) - 1) * np.var(x1, ddof=1) + (len(x0) - 1) * np.var(x0, ddof=1))
        / (len(x1) + len(x0) - 2)
    )
    if pooled < 1e-12:
        return 0.0
    return abs(float((np.mean(x1) - np.mean(x0)) / pooled))


def impute_cols(X: np.ndarray) -> np.ndarray:
    Xc = X.copy().astype(float)
    for j in range(Xc.shape[1]):
        col = Xc[:, j]
        m = np.isfinite(col)
        fill = np.nanmedian(col[m]) if m.any() else 0.0
        Xc[:, j] = np.where(m, col, fill)
    return Xc


def corr_prune_topk(X: np.ndarray, d: np.ndarray, k: int, thr: float = 0.70) -> list[int]:
    Xc = impute_cols(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(Xc.T)
    corr = np.nan_to_num(corr, nan=0.0)
    kept: list[int] = []
    for j in np.argsort(d)[::-1]:
        if len(kept) >= k:
            break
        if any(abs(corr[j, i]) >= thr for i in kept):
            continue
        kept.append(int(j))
    if len(kept) < k:
        for j in np.argsort(d)[::-1]:
            if int(j) not in kept:
                kept.append(int(j))
            if len(kept) >= k:
                break
    return kept[:k]


def load_data():
    pools = json.loads(POOLS.read_text(encoding="utf-8"))
    stable = json.loads(STABLE.read_text(encoding="utf-8"))["features"]
    raw = pd.read_csv(CACHE)
    df = raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    pool40 = [c for c in pools["pool40"] if c in df.columns]
    stable9 = [c for c in stable if c in df.columns]
    y = df["label"].to_numpy(int)
    X40 = df[pool40].to_numpy(float)
    X9 = df[stable9].to_numpy(float)
    return df, y, X40, X9, pool40, stable9


def oof_acc(X, y, cv) -> tuple[float, float, np.ndarray]:
    pred = np.zeros(len(y), dtype=int)
    for tr, te in cv.split(X, y):
        pipe = make_pipe()
        pipe.fit(X[tr], y[tr])
        pred[te] = pipe.predict(X[te])
    return (
        float(accuracy_score(y, pred)),
        float(f1_score(y, pred, zero_division=0)),
        pred,
    )


def tvt_mean(X, y, n_splits: int = N_TVT) -> dict:
    rows = []
    for seed in range(n_splits):
        sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
        tv, te = next(sss1.split(np.zeros(len(y)), y))
        sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 17)
        tr_l, va_l = next(sss2.split(np.zeros(len(tv)), y[tv]))
        tr, va = tv[tr_l], tv[va_l]
        best_C, best = C, -1.0
        for c in (0.1, 0.3, 1.0, 3.0, 10.0):
            pipe = make_pipe(c)
            pipe.fit(X[tr], y[tr])
            acc = accuracy_score(y[va], pipe.predict(X[va]))
            if acc > best:
                best, best_C = acc, c
        pipe = make_pipe(best_C)
        pipe.fit(X[tr], y[tr])
        rows.append(accuracy_score(y[te], pipe.predict(X[te])))
    arr = np.asarray(rows, float)
    return {
        "tvt_acc_mean": float(arr.mean()),
        "tvt_acc_std": float(arr.std()),
        "tvt_acc_q05": float(np.quantile(arr, 0.05)),
        "tvt_acc_q50": float(np.median(arr)),
    }


def perm_p(X, y, observed_acc: float, n_perm: int = N_PERM) -> float:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rng = np.random.default_rng(0)
    null = []
    for _ in range(n_perm):
        yp = y.copy()
        rng.shuffle(yp)
        acc, _, _ = oof_acc(X, yp, cv)
        null.append(acc)
    null = np.asarray(null)
    return float((1 + np.sum(null >= observed_acc)) / (1 + len(null)))


def evaluate_fixed(X, y, name: str, features: list[str]) -> dict:
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    loo = LeaveOneOut()
    a5, f5, _ = oof_acc(X, y, cv5)
    al, fl, _ = oof_acc(X, y, loo)
    tv = tvt_mean(X, y)
    p = perm_p(X, y, a5)
    return {
        "name": name,
        "k": int(X.shape[1]),
        "features": features,
        "cv5_acc": a5,
        "cv5_f1": f5,
        "loo_acc": al,
        "loo_f1": fl,
        **tv,
        "perm_pvalue": p,
        "protocol": "fixed",
    }


def nested_best_subset(X, y, names: list[str], k: int, outer_cv, tag: str = "cv5") -> dict:
    """Each outer fold: pick subset of size k with best inner 3-fold on train; predict test."""
    pred = np.zeros(len(y), dtype=int)
    chosen = []
    cols = list(range(X.shape[1]))
    for fold_i, (tr, te) in enumerate(outer_cv.split(X, y)):
        best_acc, best_idx = -1.0, None
        ytr = y[tr]
        # inner CV: 3-fold if possible, else LOO for tiny train
        n_classes = len(np.unique(ytr))
        if len(tr) >= 12 and n_classes > 1:
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE + fold_i)
        else:
            inner = LeaveOneOut()
        for comb in itertools.combinations(cols, k):
            idx = list(comb)
            acc, _, _ = oof_acc(X[tr][:, idx], ytr, inner)
            if acc > best_acc:
                best_acc, best_idx = acc, idx
        assert best_idx is not None
        chosen.append([names[j] for j in best_idx])
        pipe = make_pipe()
        pipe.fit(X[tr][:, best_idx], y[tr])
        pred[te] = pipe.predict(X[te][:, best_idx])
    jacc = []
    sets = [set(c) for c in chosen]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            jacc.append(len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j])))
    return {
        "name": f"nested_best_subset_k{k}_from_stable9_{tag}",
        "k": k,
        "features": sorted(set.intersection(*sets)) if sets else [],
        "fold_features": chosen,
        "cv5_acc": float(accuracy_score(y, pred)),
        "cv5_f1": float(f1_score(y, pred, zero_division=0)),
        "feature_jaccard": float(np.mean(jacc) if jacc else 1.0),
        "protocol": "nested_best_subset",
    }


def nested_topk_pool(X_pool, y, names, k: int, outer_cv) -> dict:
    pred = np.zeros(len(y), dtype=int)
    chosen = []
    for fold_i, (tr, te) in enumerate(outer_cv.split(X_pool, y)):
        d = np.array([cohens_d_abs(X_pool[tr, j], y[tr]) for j in range(X_pool.shape[1])])
        idx = corr_prune_topk(X_pool[tr], d, k=k, thr=0.70)
        chosen.append([names[j] for j in idx])
        pipe = make_pipe()
        pipe.fit(X_pool[tr][:, idx], y[tr])
        pred[te] = pipe.predict(X_pool[te][:, idx])
    sets = [set(c) for c in chosen]
    jacc = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            jacc.append(len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j])))
    return {
        "name": f"nested_topk_pool40_k{k}",
        "k": k,
        "features": sorted(set.intersection(*sets)) if sets else [],
        "fold_features": chosen,
        "cv5_acc": float(accuracy_score(y, pred)),
        "cv5_f1": float(f1_score(y, pred, zero_division=0)),
        "feature_jaccard": float(np.mean(jacc) if jacc else 1.0),
        "protocol": "nested_topk_pool40",
    }


def rank_all_subsets_loo(X, y, names: list[str], k: int) -> pd.DataFrame:
    rows = []
    for comb in itertools.combinations(range(len(names)), k):
        idx = list(comb)
        feats = [names[j] for j in idx]
        acc, f1, _ = oof_acc(X[:, idx], y, LeaveOneOut())
        rows.append({"k": k, "features": ",".join(feats), "loo_acc": acc, "loo_f1": f1})
    return pd.DataFrame(rows).sort_values(["loo_acc", "loo_f1"], ascending=False)


def curated_sets(stable9: list[str]) -> dict[str, list[str]]:
    """Evidence-based shortlists using only names present in stable9/pool."""
    # Prefer names in stable9
    s = set(stable9)
    out = {}

    def pick(cands, k, name):
        feats = [c for c in cands if c in s]
        if len(feats) >= k:
            out[name] = feats[:k]

    # univariate + nested intersection core
    pick(
        [
            "carry_right_vy_mean",
            "approach_speed_maxabs",
            "approach_track_err_std",
        ],
        3,
        "k3_uni_core",
    )
    # LOFO-important
    pick(
        [
            "lift_closure_std",
            "approach_track_err_std",
            "approach_speed_maxabs",
        ],
        3,
        "k3_lofo",
    )
    # approach + carry + lift duration
    pick(
        [
            "approach_track_err_std",
            "carry_right_vy_mean",
            "lift_duration",
        ],
        3,
        "k3_phase_cover",
    )
    pick(
        [
            "carry_right_vy_mean",
            "approach_speed_maxabs",
            "approach_track_err_std",
            "lift_closure_std",
        ],
        4,
        "k4_uni_lofo",
    )
    pick(
        [
            "approach_track_err_std",
            "approach_speed_maxabs",
            "carry_right_vy_mean",
            "prop_tilt_pitch_release",
        ],
        4,
        "k4_approach_carry_tilt",
    )
    pick(
        [
            "carry_right_vy_mean",
            "approach_speed_maxabs",
            "approach_track_err_std",
            "lift_closure_std",
            "prop_retreat_burst_speed",
        ],
        5,
        "k5_stable_top",
    )
    pick(
        [
            "approach_track_err_std",
            "approach_speed_maxabs",
            "carry_right_vy_mean",
            "carry_right_vz_mean",
            "lift_duration",
        ],
        5,
        "k5_kinematics",
    )
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, y, X40, X9, pool40, stable9 = load_data()
    name_to_idx9 = {n: i for i, n in enumerate(stable9)}
    print(f"N={len(y)} stable9={len(stable9)}", flush=True)

    results = []
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    # baseline stable9
    print("\n=== baseline stable9 ===")
    base = evaluate_fixed(X9, y, "stable9", stable9)
    results.append(base)
    print(f"  cv5={base['cv5_acc']:.3f} loo={base['loo_acc']:.3f} tvt={base['tvt_acc_mean']:.3f}")

    # A) curated fixed
    curated = curated_sets(stable9)
    print("\n=== curated fixed shortlists ===")
    for name, feats in curated.items():
        idx = [name_to_idx9[f] for f in feats]
        r = evaluate_fixed(X9[:, idx], y, name, feats)
        results.append(r)
        print(
            f"  {name}: k={r['k']} cv5={r['cv5_acc']:.3f} loo={r['loo_acc']:.3f} "
            f"tvt={r['tvt_acc_mean']:.3f}±{r['tvt_acc_std']:.3f} p={r['perm_pvalue']:.3f}"
        )

    # B) all subsets LOO ranking (optimistic selection view)
    print("\n=== enumerate subsets of stable9 by LOO ===")
    subset_frames = []
    top_fixed_from_enum = []
    for k in KS:
        ranked = rank_all_subsets_loo(X9, y, stable9, k)
        ranked.to_csv(OUT / f"stable9_all_subsets_k{k}_loo.csv", index=False)
        subset_frames.append(ranked)
        print(f"  k={k}: n_subsets={len(ranked)} best LOO={ranked.iloc[0]['loo_acc']:.3f} ({ranked.iloc[0]['features']})")
        # evaluate top-1 with full protocol (still selection-optimistic)
        feats = ranked.iloc[0]["features"].split(",")
        idx = [name_to_idx9[f] for f in feats]
        r = evaluate_fixed(X9[:, idx], y, f"enum_best_loo_k{k}", feats)
        r["protocol"] = "enum_best_loo_optimistic"
        results.append(r)
        top_fixed_from_enum.append(r)

    # C) nested best-subset from stable9 (outer 5-fold; inner 3-fold)
    print("\n=== nested best-subset from stable9 ===", flush=True)
    nested_rows = []
    for k in KS:
        n5 = nested_best_subset(X9, y, stable9, k, cv5, tag="cv5")
        print(
            f"  nested k={k}: cv5={n5['cv5_acc']:.3f} jaccard={n5['feature_jaccard']:.3f} "
            f"intersection={n5['features']}",
            flush=True,
        )
        nested_rows.append(n5)
        results.append(
            {
                "name": n5["name"],
                "k": k,
                "features": n5["features"],
                "cv5_acc": n5["cv5_acc"],
                "cv5_f1": n5["cv5_f1"],
                "loo_acc": np.nan,
                "loo_f1": np.nan,
                "tvt_acc_mean": np.nan,
                "tvt_acc_std": np.nan,
                "tvt_acc_q05": np.nan,
                "tvt_acc_q50": np.nan,
                "perm_pvalue": np.nan,
                "feature_jaccard": n5["feature_jaccard"],
                "protocol": "nested_best_subset",
                "fold_features": n5["fold_features"],
            }
        )

    # nested LOO outer for k=3 only (inner still 3-fold) — honest LOO estimate
    print("  nested LOO-outer best-subset k=3 ...", flush=True)
    nloo3 = nested_best_subset(X9, y, stable9, 3, LeaveOneOut(), tag="LOO")
    print(
        f"  nested LOO k=3: acc={nloo3['cv5_acc']:.3f} jaccard={nloo3['feature_jaccard']:.3f}",
        flush=True,
    )
    results.append(
        {
            "name": "nested_best_subset_k3_LOO",
            "k": 3,
            "features": nloo3["features"],
            "cv5_acc": np.nan,
            "cv5_f1": np.nan,
            "loo_acc": nloo3["cv5_acc"],
            "loo_f1": nloo3["cv5_f1"],
            "tvt_acc_mean": np.nan,
            "tvt_acc_std": np.nan,
            "tvt_acc_q05": np.nan,
            "tvt_acc_q50": np.nan,
            "perm_pvalue": np.nan,
            "feature_jaccard": nloo3["feature_jaccard"],
            "protocol": "nested_best_subset_loo",
            "fold_features": nloo3["fold_features"],
        }
    )

    # D) nested topk from pool40
    print("\n=== nested top-|d| from pool40 ===")
    for k in KS:
        nt = nested_topk_pool(X40, y, pool40, k, cv5)
        print(
            f"  pool40 nested k={k}: cv5={nt['cv5_acc']:.3f} jaccard={nt['feature_jaccard']:.3f} "
            f"inter={nt['features']}"
        )
        results.append(
            {
                "name": nt["name"],
                "k": k,
                "features": nt["features"],
                "cv5_acc": nt["cv5_acc"],
                "cv5_f1": nt["cv5_f1"],
                "loo_acc": np.nan,
                "loo_f1": np.nan,
                "tvt_acc_mean": np.nan,
                "tvt_acc_std": np.nan,
                "tvt_acc_q05": np.nan,
                "tvt_acc_q50": np.nan,
                "perm_pvalue": np.nan,
                "feature_jaccard": nt["feature_jaccard"],
                "protocol": "nested_topk_pool40",
                "fold_features": nt["fold_features"],
            }
        )

    # Also evaluate curated k3/k4/k5 with nested-comparable reporting already done via fixed.

    # Serialize results (fold_features as json string)
    rows_out = []
    for r in results:
        rr = dict(r)
        feats = rr.get("features", [])
        if isinstance(feats, list):
            rr["features"] = ",".join(feats)
        if "fold_features" in rr:
            rr["fold_features"] = json.dumps(rr["fold_features"])
        rows_out.append(rr)
    res_df = pd.DataFrame(rows_out)
    res_df.to_csv(OUT / "tiny_feature_comparison.csv", index=False)

    # Pick recommended: among curated + enum, prefer high LOO with small k; show nested as honest
    fixed = res_df[res_df.protocol.isin(["fixed", "enum_best_loo_optimistic"])].copy()
    fixed["loo_acc"] = fixed["loo_acc"].astype(float)
    fixed_ranked = fixed.sort_values(["loo_acc", "tvt_acc_mean"], ascending=False)

    summary = {
        "n": int(len(y)),
        "stable9": stable9,
        "curated": curated,
        "best_fixed_by_loo": fixed_ranked.head(8).to_dict(orient="records"),
        "nested_best_subset_cv5": [r for r in results if r["protocol"] == "nested_best_subset"],
        "nested_loo_k3": next(r for r in results if r["name"] == "nested_best_subset_k3_LOO"),
        "nested_pool40": [r for r in results if r["protocol"] == "nested_topk_pool40"],
        "recommendation": None,
    }

    # Recommendation rule: smallest k among curated with loo>=0.85 and tvt>=0.80 and perm<0.05;
    # else best curated by (loo + tvt); always cite nested k=3 honest number.
    cand = fixed[
        (fixed.protocol == "fixed")
        & (fixed.k <= 5)
        & (fixed.name != "stable9")
        & (fixed.loo_acc >= 0.85)
        & (fixed.tvt_acc_mean >= 0.80)
        & (fixed.perm_pvalue < 0.05)
    ].sort_values(["k", "loo_acc", "tvt_acc_mean"], ascending=[True, False, False])
    if len(cand):
        rec = cand.iloc[0].to_dict()
        reason = "smallest curated set with LOO>=0.85, TVT>=0.80, perm p<0.05"
    else:
        rec = (
            fixed[(fixed.protocol == "fixed") & (fixed.name != "stable9")]
            .sort_values(["loo_acc", "tvt_acc_mean"], ascending=False)
            .iloc[0]
            .to_dict()
        )
        reason = "best curated by LOO then TVT (thresholds not all met)"
    nested3 = next(r for r in results if r["name"] == "nested_best_subset_k3_from_stable9_cv5")
    summary["recommendation"] = {
        "preferred_fixed": {
            "name": rec["name"],
            "k": int(rec["k"]),
            "features": rec["features"].split(",") if isinstance(rec["features"], str) else rec["features"],
            "loo_acc": float(rec["loo_acc"]),
            "cv5_acc": float(rec["cv5_acc"]),
            "tvt_acc_mean": float(rec["tvt_acc_mean"]),
            "tvt_acc_std": float(rec["tvt_acc_std"]),
            "perm_pvalue": float(rec["perm_pvalue"]),
        },
        "honest_nested_k3_cv5": float(nested3["cv5_acc"]),
        "honest_nested_k3_loo": float(
            next(r for r in results if r["name"] == "nested_best_subset_k3_LOO")["loo_acc"]
        ),
        "reason": reason,
    }

    # JSON-safe nested entries
    def scrub(obj):
        if isinstance(obj, dict):
            return {k: scrub(v) for k, v in obj.items() if k != "fold_features"}
        if isinstance(obj, list):
            return [scrub(v) for v in obj]
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if obj is np.nan or (isinstance(obj, float) and np.isnan(obj)):
            return None
        return obj

    (OUT / "tiny_feature_summary.json").write_text(
        json.dumps(scrub(summary), indent=2), encoding="utf-8"
    )

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    show = fixed[(fixed.protocol == "fixed") | (fixed.protocol == "enum_best_loo_optimistic")].copy()
    show = show.sort_values("k")
    x = np.arange(len(show))
    axes[0].bar(x - 0.2, show["loo_acc"], 0.4, label="LOO", color="#4C78A8")
    axes[0].bar(x + 0.2, show["tvt_acc_mean"], 0.4, label="TVT mean", color="#54A24B")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(
        [f"{n}\n(k={k})" for n, k in zip(show["name"], show["k"])],
        rotation=30,
        ha="right",
        fontsize=7,
    )
    axes[0].axhline(0.5625, color="gray", ls="--", lw=1)
    axes[0].set_ylim(0.5, 1.05)
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Fixed / enum tiny sets")
    axes[0].legend(fontsize=8)

    nest = res_df[res_df.protocol.isin(["nested_best_subset", "nested_topk_pool40"])]
    labels = nest["name"].tolist()
    axes[1].bar(range(len(nest)), nest["cv5_acc"], color="#E45756")
    axes[1].set_xticks(range(len(nest)))
    axes[1].set_xticklabels(labels, rotation=30, ha="right", fontsize=7)
    axes[1].axhline(0.5625, color="gray", ls="--", lw=1)
    axes[1].set_ylim(0.5, 1.05)
    axes[1].set_title("Nested (honest) Acc")
    axes[1].set_ylabel("5-fold Acc")
    fig.tight_layout()
    fig.savefig(OUT / "tiny_feature_comparison.png", dpi=150)
    plt.close(fig)

    # Markdown report
    pref = summary["recommendation"]["preferred_fixed"]
    lines = [
        "# Tiny feature sets (k=3..5)",
        "",
        "## Recommendation",
        "",
        f"- **Preferred fixed shortlist:** `{pref['name']}` (k={pref['k']})",
        f"- Features: {', '.join(f'`{f}`' for f in pref['features'])}",
        f"- LOO Acc **{pref['loo_acc']:.3f}**, 5-fold **{pref['cv5_acc']:.3f}**, "
        f"TVT **{pref['tvt_acc_mean']:.3f}±{pref['tvt_acc_std']:.3f}**, perm p={pref['perm_pvalue']:.3f}",
        f"- Honest nested best-subset k=3: 5-fold **{summary['recommendation']['honest_nested_k3_cv5']:.3f}**, "
        f"LOO **{summary['recommendation']['honest_nested_k3_loo']:.3f}**",
        f"- Reason: {summary['recommendation']['reason']}",
        "",
        "## Curated & enum fixed results",
        "",
        fixed_ranked[
            ["name", "k", "protocol", "cv5_acc", "loo_acc", "tvt_acc_mean", "tvt_acc_std", "perm_pvalue", "features"]
        ].to_string(index=False),
        "",
        "## Nested honest protocols",
        "",
        res_df[res_df.protocol.str.contains("nested")][
            ["name", "k", "cv5_acc", "loo_acc", "feature_jaccard", "features"]
        ].to_string(index=False),
        "",
        "## Notes",
        "",
        "- `enum_best_loo_*`는 전체 데이터 LOO로 부분집합을 고른 뒤 재평가 → **선택 낙관** 가능. 참고용.",
        "- `nested_best_subset_*`는 fold train에서만 부분집합을 고르므로 tiny-set의 공정 하한에 가깝다.",
        "- stable9 대비 k=3~5가 LOO/TVT에서 비슷하면 **더 작은 셋 우선**.",
        "",
        "## Artifacts",
        "",
        "- `tiny_feature_comparison.csv`",
        "- `tiny_feature_summary.json`",
        "- `stable9_all_subsets_k{3,4,5}_loo.csv`",
        "- `tiny_feature_comparison.png`",
    ]
    (OUT / "tiny_feature_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n=== RECOMMENDATION ===")
    print(json.dumps(summary["recommendation"], indent=2))
    print(f"Wrote {OUT / 'tiny_feature_report.md'}")


if __name__ == "__main__":
    main()
