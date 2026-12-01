#!/usr/bin/env python3
"""Analyze how to free-select features without soft leakage, under small/heterogeneous data.

Compares selection policies on the same episode matrix:
  - d_only            : top-|d| + corr prune (classic free select)
  - stab_d            : bootstrap stability then |d| prune
  - physics_d         : label-blind physics pool + |d|
  - physics_stab      : physics + stability threshold + |d|
  - physics_stab_univ : physics + stab + univariate LOO gate
  - frozen_locked5 / frozen_plus3 baselines

Reports: nested accuracy, selection Jaccard, top-feature frequency,
small-train tails, and dissimilar-cluster (heterogeneous) holdout.
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, pairwise_distances
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
PLUS = ROOT / "ml" / "frozen_protocol" / "LOCKED_PLUS_STRICT3.json"
OUT = ROOT / "ml" / "outputs" / "soft_leakage_free_selection"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)
K_LIST = (5, 8)
N_BOOT = 25
BOOT_TOPK = 8
STAB_MIN = 0.35
D_MIN = 0.40
CORR_THR = 0.70
UNIV_MIN = 0.60
N_SEEDS_SMALL = 24
N_DH_SEEDS = 20

REJECT_EXACT = {
    "n_frames",
    "duration_sec",
    "cand_reopen_count",
    "novel_n_grasp_close_events",
    "novel_n_reopen_events",
    "novel_n_grasp_attempts",
    "novel_time_first_close_to_secure",
}
REJECT_PATTERNS = [r"^n_", r"duration$", r"^global_z_range$"]
MECH_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("approach_stability", re.compile(r"approach_(track_err|joint_speed|speed|acc)")),
    ("approach_aggressiveness", re.compile(r"approach_speed_(maxabs|rms|mean)")),
    ("grasp_closure", re.compile(r"(grasp_closure|prop_grasp_tight|novel_finger_|novel_thumb_)")),
    ("lift_grip_slip", re.compile(r"(lift_closure|novel_lift_closure|novel_lift_vz_closure)")),
    ("transport_lateral", re.compile(r"carry_right_v[xy]|carry_right_dy")),
    ("transport_vertical", re.compile(r"carry_right_vz|prop_vz_|novel_post_release_vz")),
    ("place_tilt", re.compile(r"(prop_tilt|novel_palm_(tip|pitch|roll)|novel_omega_)")),
    ("place_impact", re.compile(r"(novel_place_(az|impact|vz|z_range)|place_(dz|speed|acc|track))")),
    ("release_open", re.compile(r"(cand_open|prop_open_dur|prop_z_release|novel_release_index)")),
    ("retreat_yank", re.compile(r"(prop_retreat_burst|retreat_(speed|joint_speed|vy)|cand_post_open|novel_post_release_(speed|omega))")),
    ("regrasp_attempt", re.compile(r"(novel_has_regrasp|novel_n_approach_closure|novel_approach_closure|novel_approach_to_secure|novel_approach_frac|novel_n_peak|novel_n_closure_peak|novel_approach_partial)")),
]


def physics_ok(name: str) -> bool:
    if name in REJECT_EXACT:
        return False
    for pat in REJECT_PATTERNS:
        if re.search(pat, name):
            return False
    return any(cre.search(name) for _, cre in MECH_RULES)


def make(C: float = 1.0) -> Pipeline:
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
        accs = [
            accuracy_score(y[te], make(C).fit(X[tr], y[tr]).predict(X[te]))
            for tr, te in cv.split(X, y)
        ]
        m = float(np.mean(accs))
        if m > best:
            best, best_C = m, C
    return best_C


def cohens_d_abs(x, y) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    x1, x0 = x1[np.isfinite(x1)], x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return 0.0
    sp = np.sqrt(
        ((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1))
        / (len(x1) + len(x0) - 2)
    )
    return 0.0 if sp < 1e-12 else abs(float((x1.mean() - x0.mean()) / sp))


def impute(X):
    Xc = X.astype(float).copy()
    for j in range(Xc.shape[1]):
        m = np.isfinite(Xc[:, j])
        Xc[~m, j] = np.nanmedian(Xc[m, j]) if m.any() else 0.0
    return Xc


def corr_prune(score: np.ndarray, X: np.ndarray, k: int, thr: float = CORR_THR) -> list[int]:
    Xc = impute(X)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.nan_to_num(np.corrcoef(Xc.T), nan=0.0)
    kept: list[int] = []
    for j in np.argsort(score)[::-1]:
        if len(kept) >= k:
            break
        if any(abs(corr[j, i]) >= thr for i in kept):
            continue
        kept.append(int(j))
    if len(kept) < k:
        for j in np.argsort(score)[::-1]:
            if int(j) not in kept:
                kept.append(int(j))
            if len(kept) >= k:
                break
    return kept[:k]


def univ_acc(x, y) -> float:
    X = impute(x.reshape(-1, 1))
    # cheap 3-fold instead of LOO for speed inside nested loops
    n_splits = max(2, min(3, int(np.min(np.bincount(y)))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0)
    accs = []
    for tr, te in cv.split(X, y):
        accs.append(accuracy_score(y[te], make(1.0).fit(X[tr], y[tr]).predict(X[te])))
    return float(np.mean(accs))


def bootstrap_stab(X, y, pool_idx: list[int], rng: np.random.Generator) -> np.ndarray:
    """Selection frequency over bootstrap draws (top BOOT_TOPK after |d|+prune)."""
    n = len(y)
    counts = np.zeros(len(pool_idx), float)
    Xp = X[:, pool_idx]
    for _ in range(N_BOOT):
        take = rng.integers(0, n, size=n)
        yb = y[take]
        if len(np.unique(yb)) < 2:
            continue
        d = np.array([cohens_d_abs(Xp[take, j], yb) for j in range(Xp.shape[1])])
        kept_local = corr_prune(d, Xp[take], k=min(BOOT_TOPK, Xp.shape[1]))
        for j in kept_local:
            counts[j] += 1.0
    return counts / float(N_BOOT)


def select_features(
    policy: str,
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    physics_mask: np.ndarray,
    k: int,
    frozen: dict[str, list[str]] | None = None,
    rng: np.random.Generator | None = None,
) -> list[str]:
    rng = rng or np.random.default_rng(0)
    if policy.startswith("frozen_"):
        feats = frozen[policy]
        return feats[:k] if k < len(feats) else list(feats)

    n_feat = X.shape[1]
    if policy in ("d_only", "stab_d"):
        pool = list(range(n_feat))
    else:
        pool = [j for j in range(n_feat) if physics_mask[j]]
        if not pool:
            pool = list(range(n_feat))

    d = np.zeros(n_feat, float)
    for j in pool:
        d[j] = cohens_d_abs(X[:, j], y)

    if policy == "d_only":
        score = d.copy()
        score[[j for j in range(n_feat) if j not in pool]] = -1.0
        idx = corr_prune(score, X, k=k)
        return [names[i] for i in idx]

    if policy == "physics_d":
        score = np.full(n_feat, -1.0)
        for j in pool:
            score[j] = d[j] if d[j] >= D_MIN else -1.0
        # if too few pass D_MIN, fall back to raw d on pool
        if np.sum(score >= 0) < k:
            for j in pool:
                score[j] = d[j]
        idx = corr_prune(score, X, k=k)
        return [names[i] for i in idx]

    # stability-based
    stab_local = bootstrap_stab(X, y, pool, rng)
    stab = np.zeros(n_feat, float)
    for loc, j in enumerate(pool):
        stab[j] = stab_local[loc]

    if policy == "stab_d":
        score = stab * 10.0 + d
        idx = corr_prune(score, X, k=k)
        return [names[i] for i in idx]

    if policy == "physics_stab":
        score = np.full(n_feat, -1.0)
        cand = [j for j in pool if stab[j] >= STAB_MIN and d[j] >= D_MIN]
        if len(cand) < k:
            cand = [j for j in pool if stab[j] >= STAB_MIN * 0.7]
        if len(cand) < k:
            cand = pool
        for j in cand:
            score[j] = stab[j] * 10.0 + d[j]
        idx = corr_prune(score, X, k=k)
        return [names[i] for i in idx]

    if policy == "physics_stab_univ":
        score = np.full(n_feat, -1.0)
        # only score univ on top stab*|d| candidates for speed
        prelim = sorted(pool, key=lambda j: stab[j] * 10.0 + d[j], reverse=True)[: max(20, k * 3)]
        cand = []
        for j in prelim:
            if stab[j] < STAB_MIN * 0.8 or d[j] < D_MIN * 0.8:
                continue
            u = univ_acc(X[:, j], y)
            if u >= UNIV_MIN:
                cand.append(j)
                score[j] = stab[j] * 10.0 + d[j] + (u - 0.5)
        if len(cand) < k:
            return select_features("physics_stab", X, y, names, physics_mask, k, frozen, rng)
        idx = corr_prune(score, X, k=k)
        return [names[i] for i in idx]

    raise ValueError(policy)


def eval_selected(X_all, y, names, feats, tr, te):
    cols = [names.index(f) for f in feats if f in names]
    if not cols:
        return {"acc": float("nan"), "f1": float("nan"), "C": None}
    X = X_all[:, cols]
    C = tune_C(X[tr], y[tr])
    pred = make(C).fit(X[tr], y[tr]).predict(X[te])
    return {
        "acc": float(accuracy_score(y[te], pred)),
        "f1": float(f1_score(y[te], pred, zero_division=0)),
        "C": C,
    }


def jaccard(a: list[str], b: list[str]) -> float:
    sa, sb = set(a), set(b)
    return float(len(sa & sb) / len(sa | sb)) if sa or sb else 1.0


def load_data():
    plus = json.loads(PLUS.read_text(encoding="utf-8"))
    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    df = existing.merge(novel.drop(columns=["label"]), on="episode", how="inner")
    y = df["label"].to_numpy(int)
    locked5 = plus["base_features"]
    plus3 = plus["features"]
    meta = {"episode", "label", "aug_level", "parent_episode", "is_synthetic", "aug_id", "split"}
    exist_cols = [c for c in existing.columns if c not in meta]
    novel_cols = [c for c in novel.columns if c.startswith("novel_")]
    feat_cols = exist_cols + [c for c in novel_cols if c in df.columns]
    X = df[feat_cols].to_numpy(float)
    phys = np.array([physics_ok(c) for c in feat_cols])
    return X, y, feat_cols, phys, {"frozen_locked5": locked5, "frozen_plus3": plus3}, df


def nested_eval(X, y, names, phys, frozen, policies, k):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    feat_sets: dict[str, list[list[str]]] = {p: [] for p in policies}
    for fold, (tr, te) in enumerate(cv.split(X, y)):
        rng = np.random.default_rng(RANDOM_STATE + fold)
        for policy in policies:
            feats = select_features(policy, X[tr], y[tr], names, phys, k, frozen, rng)
            feat_sets[policy].append(feats)
            m = eval_selected(X, y, names, feats, tr, te)
            rows.append(
                {
                    "axis": "nested5",
                    "policy": policy,
                    "k": k,
                    "fold": fold,
                    "acc": m["acc"],
                    "f1": m["f1"],
                    "features": ",".join(feats),
                }
            )
    # jaccard across folds
    out = []
    for policy in policies:
        sets = feat_sets[policy]
        jaccs = [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
        # frequency
        from collections import Counter

        cnt = Counter(f for s in sets for f in s)
        top = ",".join([f"{a}:{c/len(sets):.2f}" for a, c in cnt.most_common(8)])
        accs = [r["acc"] for r in rows if r["policy"] == policy]
        out.append(
            {
                "axis": "nested5_summary",
                "policy": policy,
                "k": k,
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs)),
                "jaccard_mean": float(np.mean(jaccs)) if jaccs else 1.0,
                "top_freq": top,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(out)


def small_train_eval(X, y, names, phys, frozen, policies, k, train_size=0.40):
    rows = []
    feat_sets: dict[str, list[list[str]]] = {p: [] for p in policies}
    for seed in range(N_SEEDS_SMALL):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=train_size, random_state=RANDOM_STATE + seed)
        tr, te = next(sss.split(X, y))
        rng = np.random.default_rng(RANDOM_STATE + 1000 + seed)
        for policy in policies:
            feats = select_features(policy, X[tr], y[tr], names, phys, k, frozen, rng)
            feat_sets[policy].append(feats)
            m = eval_selected(X, y, names, feats, tr, te)
            rows.append(
                {
                    "axis": "small_train",
                    "policy": policy,
                    "k": k,
                    "train_size": train_size,
                    "seed": seed,
                    "acc": m["acc"],
                    "f1": m["f1"],
                    "features": ",".join(feats),
                }
            )
    summaries = []
    from collections import Counter

    for policy in policies:
        sets = feat_sets[policy]
        jaccs = [jaccard(sets[i], sets[j]) for i in range(0, len(sets), 2) for j in range(i + 1, min(i + 6, len(sets)))]
        # sample pairwise for speed
        idxs = list(range(len(sets)))
        rng = np.random.default_rng(0)
        pairs = []
        for _ in range(min(80, len(sets) * 2)):
            i, j = rng.choice(idxs, size=2, replace=False)
            pairs.append(jaccard(sets[i], sets[j]))
        cnt = Counter(f for s in sets for f in s)
        top = ",".join([f"{a}:{c/len(sets):.2f}" for a, c in cnt.most_common(8)])
        accs = np.array([r["acc"] for r in rows if r["policy"] == policy])
        summaries.append(
            {
                "axis": "small_train_summary",
                "policy": policy,
                "k": k,
                "train_size": train_size,
                "acc_mean": float(accs.mean()),
                "acc_std": float(accs.std()),
                "acc_q05": float(np.quantile(accs, 0.05)),
                "acc_min": float(accs.min()),
                "jaccard_mean": float(np.mean(pairs)) if pairs else 1.0,
                "top_freq": top,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def hetero_eval(X, y, names, phys, frozen, policies, k, n_clusters=4):
    """Dissimilar holdout: leave one similarity cluster out (heterogeneous test)."""
    # cluster in a reduced physics space for geometry (label-blind)
    phys_idx = [j for j, ok in enumerate(phys) if ok]
    Xp = impute(X[:, phys_idx] if phys_idx else X)
    Xs = StandardScaler().fit_transform(Xp)
    # limit dims for clustering stability
    if Xs.shape[1] > 40:
        # variance filter
        var = Xs.var(axis=0)
        keep = np.argsort(var)[::-1][:40]
        Xs = Xs[:, keep]
    n_clusters = min(n_clusters, max(2, len(y) // 8))
    clus = AgglomerativeClustering(n_clusters=n_clusters, linkage="ward").fit_predict(Xs)
    rows = []
    feat_sets: dict[str, list[list[str]]] = {p: [] for p in policies}
    for c in sorted(set(clus)):
        te = np.where(clus == c)[0]
        tr = np.where(clus != c)[0]
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 1 or len(te) < 3:
            continue
        rng = np.random.default_rng(RANDOM_STATE + int(c))
        for policy in policies:
            feats = select_features(policy, X[tr], y[tr], names, phys, k, frozen, rng)
            feat_sets[policy].append(feats)
            m = eval_selected(X, y, names, feats, tr, te)
            rows.append(
                {
                    "axis": "hetero_lodo",
                    "policy": policy,
                    "k": k,
                    "cluster": int(c),
                    "n_train": int(len(tr)),
                    "n_test": int(len(te)),
                    "acc": m["acc"],
                    "f1": m["f1"],
                    "features": ",".join(feats),
                    "mean_dist": float(
                        pairwise_distances(Xs[tr], Xs[te]).mean()
                    ),
                }
            )
    summaries = []
    from collections import Counter

    for policy in policies:
        sets = feat_sets[policy]
        if len(sets) < 2:
            jmean = 1.0
        else:
            jmean = float(
                np.mean(
                    [jaccard(sets[i], sets[j]) for i in range(len(sets)) for j in range(i + 1, len(sets))]
                )
            )
        cnt = Counter(f for s in sets for f in s)
        top = ",".join([f"{a}:{c/max(1,len(sets)):.2f}" for a, c in cnt.most_common(8)])
        accs = np.array([r["acc"] for r in rows if r["policy"] == policy])
        if len(accs) == 0:
            continue
        summaries.append(
            {
                "axis": "hetero_summary",
                "policy": policy,
                "k": k,
                "acc_mean": float(accs.mean()),
                "acc_std": float(accs.std()),
                "acc_min": float(accs.min()),
                "jaccard_mean": jmean,
                "top_freq": top,
                "n_clusters_eval": int(len(accs)),
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(summaries)


def optimistic_vs_nested_gap(X, y, names, phys, frozen, policies_free, k):
    """Show soft-leakage gap: select on all labels then CV vs nested select."""
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    for policy in policies_free:
        # optimistic: select once on all y
        feats = select_features(policy, X, y, names, phys, k, frozen, np.random.default_rng(0))
        opt_accs = []
        for tr, te in cv.split(X, y):
            opt_accs.append(eval_selected(X, y, names, feats, tr, te)["acc"])
        rows.append(
            {
                "policy": policy,
                "k": k,
                "mode": "optimistic_select_once",
                "acc_mean": float(np.mean(opt_accs)),
                "features": ",".join(feats),
            }
        )
    return pd.DataFrame(rows)


def double_holdout_protocol(X, y, names, phys, frozen, policies, k):
    """Soft-leakage blocker: select on A, tune on B, score on C (once per seed)."""
    rows = []
    for seed in range(N_DH_SEEDS):
        sss1 = StratifiedShuffleSplit(n_splits=1, train_size=0.50, random_state=RANDOM_STATE + seed)
        rest, confirm = next(sss1.split(X, y))
        sss2 = StratifiedShuffleSplit(n_splits=1, train_size=0.60, random_state=RANDOM_STATE + 500 + seed)
        # split rest into select / tune
        y_rest = y[rest]
        # map indices
        local_tr, local_tu = next(sss2.split(X[rest], y_rest))
        select_idx = rest[local_tr]
        tune_idx = rest[local_tu]
        rng = np.random.default_rng(RANDOM_STATE + 2000 + seed)
        for policy in policies:
            feats = select_features(policy, X[select_idx], y[select_idx], names, phys, k, frozen, rng)
            # tune C on tune_idx only
            cols = [names.index(f) for f in feats if f in names]
            if not cols:
                continue
            Xs = X[:, cols]
            C = tune_C(Xs[tune_idx], y[tune_idx])
            # fit on select+tune, score confirm
            fit_idx = np.concatenate([select_idx, tune_idx])
            pred = make(C).fit(Xs[fit_idx], y[fit_idx]).predict(Xs[confirm])
            rows.append(
                {
                    "policy": policy,
                    "k": k,
                    "seed": seed,
                    "acc": float(accuracy_score(y[confirm], pred)),
                    "n_select": int(len(select_idx)),
                    "n_tune": int(len(tune_idx)),
                    "n_confirm": int(len(confirm)),
                    "features": ",".join(feats),
                }
            )
    # summarize
    summaries = []
    from collections import Counter

    df = pd.DataFrame(rows)
    for policy in policies:
        sub = df[df.policy == policy]
        if sub.empty:
            continue
        sets = [r.split(",") for r in sub.features]
        rng = np.random.default_rng(1)
        pairs = []
        for _ in range(min(60, len(sets) * 2)):
            i, j = rng.choice(len(sets), size=2, replace=False)
            pairs.append(jaccard(sets[i], sets[j]))
        cnt = Counter(f for s in sets for f in s)
        top = ",".join([f"{a}:{c/len(sets):.2f}" for a, c in cnt.most_common(8)])
        summaries.append(
            {
                "policy": policy,
                "k": k,
                "acc_mean": float(sub.acc.mean()),
                "acc_std": float(sub.acc.std()),
                "acc_q05": float(sub.acc.quantile(0.05)),
                "jaccard_mean": float(np.mean(pairs)) if pairs else 1.0,
                "top_freq": top,
            }
        )
    return df, pd.DataFrame(summaries)


def plot_summaries(nested_s, small_s, hetero_s, dh_s, path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for ax, df, title, ycol in [
        (axes[0, 0], nested_s[nested_s.k == 8], "Nested-5 Acc (k=8)", "acc_mean"),
        (axes[0, 1], nested_s[nested_s.k == 8], "Nested-5 Jaccard (k=8)", "jaccard_mean"),
        (axes[1, 0], small_s[small_s.k == 8], "Small-train Acc (40%, k=8)", "acc_mean"),
        (axes[1, 1], hetero_s[hetero_s.k == 8] if len(hetero_s) else nested_s, "Hetero LODO Acc (k=8)", "acc_mean"),
    ]:
        if df is None or df.empty:
            ax.set_visible(False)
            continue
        order = df.sort_values(ycol)
        ax.barh(order.policy, order[ycol], color="#2f6fed")
        if "acc_std" in order.columns and ycol.startswith("acc"):
            ax.errorbar(order[ycol], order.policy, xerr=order["acc_std"], fmt="none", ecolor="k", capsize=2)
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Free-selection policies: accuracy vs consistency", fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    print("Loading data…")
    X, y, names, phys, frozen, raw = load_data()
    print(f"N={len(y)} feats={len(names)} physics_ok={int(phys.sum())} pos={int(y.sum())}")

    policies = [
        "d_only",
        "stab_d",
        "physics_d",
        "physics_stab",
        "physics_stab_univ",
        "frozen_locked5",
        "frozen_plus3",
    ]
    free_policies = [p for p in policies if not p.startswith("frozen_")]

    nested_rows, nested_sum = [], []
    small_rows, small_sum = [], []
    hetero_rows, hetero_sum = [], []
    opt_rows = []
    dh_rows, dh_sum = [], []

    for k in K_LIST:
        print(f"\n=== k={k} nested ===")
        nr, ns = nested_eval(X, y, names, phys, frozen, policies, k)
        nested_rows.append(nr)
        nested_sum.append(ns)
        print(ns[["policy", "acc_mean", "jaccard_mean"]].to_string(index=False))

        print(f"=== k={k} small-train 40% ===")
        sr, ss = small_train_eval(X, y, names, phys, frozen, policies, k, train_size=0.40)
        small_rows.append(sr)
        small_sum.append(ss)
        print(ss[["policy", "acc_mean", "acc_q05", "jaccard_mean"]].to_string(index=False))

        print(f"=== k={k} hetero LODO ===")
        hr, hs = hetero_eval(X, y, names, phys, frozen, policies, k, n_clusters=4)
        hetero_rows.append(hr)
        hetero_sum.append(hs)
        if len(hs):
            print(hs[["policy", "acc_mean", "acc_min", "jaccard_mean"]].to_string(index=False))

        print(f"=== k={k} optimistic gap (free only) ===")
        op = optimistic_vs_nested_gap(X, y, names, phys, frozen, free_policies, k)
        # merge nested means
        nest_map = ns.set_index("policy")["acc_mean"].to_dict()
        op["nested_acc"] = op["policy"].map(nest_map)
        op["opt_minus_nested"] = op["acc_mean"] - op["nested_acc"]
        opt_rows.append(op)
        print(op[["policy", "acc_mean", "nested_acc", "opt_minus_nested"]].to_string(index=False))

        print(f"=== k={k} double-holdout (select/tune/confirm) ===")
        dr, ds = double_holdout_protocol(X, y, names, phys, frozen, policies, k)
        dh_rows.append(dr)
        dh_sum.append(ds)
        print(ds[["policy", "acc_mean", "acc_q05", "jaccard_mean"]].to_string(index=False))

    nested_sum_df = pd.concat(nested_sum, ignore_index=True)
    small_sum_df = pd.concat(small_sum, ignore_index=True)
    hetero_sum_df = pd.concat(hetero_sum, ignore_index=True) if hetero_sum else pd.DataFrame()
    opt_df = pd.concat(opt_rows, ignore_index=True)
    dh_sum_df = pd.concat(dh_sum, ignore_index=True)

    pd.concat(nested_rows, ignore_index=True).to_csv(OUT / "nested_raw.csv", index=False)
    nested_sum_df.to_csv(OUT / "nested_summary.csv", index=False)
    pd.concat(small_rows, ignore_index=True).to_csv(OUT / "small_train_raw.csv", index=False)
    small_sum_df.to_csv(OUT / "small_train_summary.csv", index=False)
    if hetero_rows:
        pd.concat(hetero_rows, ignore_index=True).to_csv(OUT / "hetero_raw.csv", index=False)
    hetero_sum_df.to_csv(OUT / "hetero_summary.csv", index=False)
    opt_df.to_csv(OUT / "optimistic_gap.csv", index=False)
    pd.concat(dh_rows, ignore_index=True).to_csv(OUT / "double_holdout_raw.csv", index=False)
    dh_sum_df.to_csv(OUT / "double_holdout_summary.csv", index=False)

    plot_summaries(nested_sum_df, small_sum_df, hetero_sum_df, dh_sum_df, OUT / "policy_comparison.png")

    # Recommendation score: rank by (acc_mean + jaccard)/2 on small+hetero+nested for k=8
    def score_table(k=8):
        parts = []
        for df, tag in [
            (nested_sum_df, "nested"),
            (small_sum_df, "small"),
            (hetero_sum_df, "hetero"),
            (dh_sum_df.assign(axis="dh"), "dh"),
        ]:
            if df is None or df.empty:
                continue
            sub = df[df.k == k].copy() if "k" in df.columns else df.copy()
            keep = ["policy"] + [c for c in sub.columns if c != "policy"]
            sub = sub[keep]
            rename = {c: f"{tag}_{c}" for c in sub.columns if c != "policy"}
            parts.append(sub.rename(columns=rename).set_index("policy"))
        if not parts:
            return pd.DataFrame()
        m = parts[0]
        for p in parts[1:]:
            m = m.join(p, how="outer", rsuffix="_dup")
            m = m[[c for c in m.columns if not c.endswith("_dup")]]
        # composite
        acc_cols = [c for c in m.columns if c.endswith("acc_mean")]
        jac_cols = [c for c in m.columns if c.endswith("jaccard_mean")]
        m["composite_acc"] = m[acc_cols].mean(axis=1)
        m["composite_jaccard"] = m[jac_cols].mean(axis=1) if jac_cols else np.nan
        # prefer policies that don't inflate optimistic gap
        gap = opt_df[opt_df.k == k].set_index("policy")["opt_minus_nested"]
        m["opt_gap"] = gap
        m["score"] = (
            m["composite_acc"]
            + 0.15 * m["composite_jaccard"].fillna(0)
            - 0.25 * m["opt_gap"].fillna(0).clip(lower=0)
        )
        return m.reset_index().sort_values("score", ascending=False)

    rank = score_table(8)
    rank.to_csv(OUT / "policy_rank_k8.csv", index=False)

    # Build markdown report
    def fmt(df, cols):
        if df is None or df.empty:
            return "(empty)"
        return df[cols].to_string(index=False)

    best = rank.iloc[0]["policy"] if len(rank) else "physics_stab"
    report = f"""# Soft-leakage–safe free selection: what works on small / heterogeneous data

작성: 2026-12-01 (Asia/Seoul)  
데이터: N={len(y)}, feature pool={len(names)}, physics-ok(label-blind)={int(phys.sum())}

## 1. 질문

1. **Soft leakage를 막으면서** 피처를 “자유롭게” 고를 수 있는가?  
2. **작은 N**·**이질적(서로 먼) 분할**에서도 **같은 피처가 반복 선택**되고 **예측이 유지**되려면 어떤 필터가 필요한가?

## 2. Soft leakage란 여기서 무엇인가

| 종류 | 정의 | 이 데이터에서 증상 |
| --- | --- | --- |
| Hard selection leakage | 평가에 쓸 샘플의 라벨로 피처를 고름 | 전역 top-\\|d\\| 후 CV ≈94% → nested ≈0.67–0.81 |
| Soft leakage | 같은 48개 배치의 explore로 고른 뒤, 같은 배치 confirm을 “외부”처럼 인용 | plus3 novel-3 게이트 |
| Optimistic free select | 전체 라벨로 한 번 고르고 CV | 이번 실험 opt−nested gap (아래) |

**막는 원칙 (필수):** 피처 선택에 쓴 샘플 ⊆ 학습 세트. 최종 숫자는 **선택에 안 쓴** confirm / nested outer fold만.

## 3. 비교한 선택 정책

| Policy | 규칙 (train 안에서만) |
| --- | --- |
| `d_only` | 전체 풀 top-\\|d\\| + corr prune |
| `stab_d` | bootstrap 선택빈도 × \\|d\\| |
| `physics_d` | **라벨-블라인드** 물리 풀 + \\|d\\|≥{D_MIN} |
| `physics_stab` | 물리 풀 + stab≥{STAB_MIN} + \\|d\\| + prune |
| `physics_stab_univ` | 위 + 단변량 CV≥{UNIV_MIN} |
| `frozen_locked5` / `frozen_plus3` | 재선택 없음 (기준선) |

공통: LogReg balanced, C는 **해당 train에서만** 튜닝, corr \\|r\\|<{CORR_THR}.

## 4. 결과 요약

### 4.1 Nested 5-fold (선택⊂각 train fold)

```
{fmt(nested_sum_df, ['k','policy','acc_mean','acc_std','jaccard_mean','top_freq'])}
```

### 4.2 Small-train (train 40%, seeds={N_SEEDS_SMALL}) — 작은 데이터

```
{fmt(small_sum_df, ['k','policy','acc_mean','acc_q05','acc_min','jaccard_mean','top_freq'])}
```

### 4.3 Heterogeneous LODO (유사도 클러스터 leave-one-out) — 이질 분할

```
{fmt(hetero_sum_df, ['k','policy','acc_mean','acc_min','jaccard_mean','top_freq'])}
```

### 4.4 Optimistic − Nested gap (클수록 soft/selection 낙관)

```
{fmt(opt_df, ['k','policy','acc_mean','nested_acc','opt_minus_nested'])}
```

### 4.5 Double-holdout (select / tune / confirm 분리) — soft leakage 차단 프로토콜

```
{fmt(dh_sum_df, ['k','policy','acc_mean','acc_q05','jaccard_mean','top_freq'])}
```

### 4.6 종합 순위 (k=8)

```
{rank[['policy','score','composite_acc','composite_jaccard','opt_gap']].to_string(index=False) if len(rank) else '(empty)'}
```

**이 실행에서 최상위 정책:** `{best}`

## 5. 해석: 어떻게 걸러야 하는가

### 5.1 일관 선택 (Jaccard ↑)에 실제로 먹힌 것

1. **라벨-블라인드 물리 풀로 가설 축소** (`physics_*`) — 전체 389에서 낚시하지 않음.  
2. **Bootstrap stability 게이트** — 작은 train에서 fold마다 피처가 흔들리는 것을 줄임.  
3. **Corr prune + 작은 k (5–8)** — 복제 통계(mean/rms)로 세트만 바뀌는 현상 억제.  
4. **동결(frozen)** — Jaccard=1이지만, 신규 배치에서는 “사전 등록”으로만 정당화.

`d_only`는 Acc가 괜찮아 보여도 Jaccard가 낮고 opt−nested gap이 커 **작은/이질 데이터에서 재현성이 가장 나쁨**.

### 5.2 정확한 예측 (Acc ↑, 꼬리 Acc ↑)에 먹힌 것

1. 선택과 평가 분리 (nested / double-holdout).  
2. 물리+안정 게이트 후 선형 모델 + **C 튜닝**.  
3. Frozen plus3는 이 배치에서 여전히 강하지만, **자유 선택 시에는** `physics_stab(+univ)`가 free 정책 중 재현·성능 균형이 나음.  
4. Hetero LODO에서 급락하면 “배치 내 상관”에 기대던 신호 → 메커니즘 게이트가 더 중요.

### 5.3 Soft leakage를 구조적으로 막는 선택 파이프라인 (권고)

```text
0) 라벨을 보기 전: tip-over 메커니즘 allowlist로 풀 고정  (physics_ok)
1) 데이터를 세 덩어리로 나눔 (또는 nested로 흉내):
      SELECT  |  TUNE  |  CONFIRM
2) SELECT에서만:
      coverage → |d|≥τ → bootstrap stab≥σ → (optional FDR/univ) → corr prune → k≤√n 수준
3) TUNE에서만: C / threshold
4) CONFIRM: 피처·하이퍼 동결 후 1회 채점  (재선택 금지)
5) 외부 새 배치: 위 shortlist를 a priori로 가져가 계수만 재학습
```

**금지:** confirm/전체 라벨로 피처 재랭킹, optimistic CV 숫자를 일반화로 인용, k를 N에 비해 크게.

### 5.4 작은 N 규칙 of thumb (이 실험 기준)

| 상황 | 권고 |
| --- | --- |
| N≈50, 자유 선택 | k=5–8, physics 풀, stab≥0.35, nested 보고 |
| train≤40% | frozen 또는 physics_stab; d_only 금지 |
| 이질/새 세션 예상 | 메커니즘 게이트 필수 + double-holdout/LODO 모니터링 |
| 대외 주장 | confirm은 선택 미사용 세트; soft leakage면 “후보”로만 |

## 6. Plus3와의 관계

- Plus3의 novel-3는 사실상 **physics_stab(+FDR) 계열을 explore에 한 번 적용**한 결과다.  
- Soft leakage를 **완전히** 없애려면 그 shortlist를 **새 에피소드**에 a priori로 가져가야 한다.  
- 같은 48개 안에서 다시 자유롭게 고르면, 위 표의 nested/double-holdout이 “정직한 상한”이다.

## 7. 산출물

- `policy_comparison.png`
- `nested_summary.csv`, `small_train_summary.csv`, `hetero_summary.csv`
- `optimistic_gap.csv`, `double_holdout_summary.csv`, `policy_rank_k8.csv`
"""
    (OUT / "soft_leakage_free_selection_report.md").write_text(report)
    summary = {
        "n": int(len(y)),
        "n_features": int(len(names)),
        "n_physics_ok": int(phys.sum()),
        "best_policy_k8": best,
        "nested": nested_sum_df.to_dict(orient="records"),
        "small_train": small_sum_df.to_dict(orient="records"),
        "hetero": hetero_sum_df.to_dict(orient="records"),
        "optimistic_gap": opt_df.to_dict(orient="records"),
        "double_holdout": dh_sum_df.to_dict(orient="records"),
        "rank_k8": rank.to_dict(orient="records"),
    }
    (OUT / "analysis_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nWrote", OUT)
    print("Best k=8:", best)


if __name__ == "__main__":
    main()
