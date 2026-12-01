#!/usr/bin/env python3
"""Strict5 performance under varying test sizes and data characteristics."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent  # ml/strict5
ROOT = HERE.parents[2]  # repo root
OUT = BUNDLE / "results" / "02_split_stress"
OUT.mkdir(parents=True, exist_ok=True)
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"

STRICT5 = [
    "carry_right_vy_mean",
    "approach_track_err_std",
    "novel_post_release_omega_max",
    "novel_finger_sync_at_grasplift_mean",
    "novel_lift_closure_slope",
]
THEIR_TEST = {10, 15, 18, 26, 30, 34, 47, 48}
RNG = np.random.default_rng(42)
C_GRID = (0.1, 0.3, 1.0, 3.0, 10.0)


def load_xy():
    cache = {}
    with CACHE.open() as f:
        for r in csv.DictReader(f):
            if r.get("is_synthetic", "0") not in ("0", "False", "false"):
                continue
            cache[int(float(r["episode"]))] = r
    novel = {}
    with NOVEL.open() as f:
        for r in csv.DictReader(f):
            novel[int(float(r["episode"]))] = r
    eps = sorted(cache)
    X, y, ids = [], [], []
    for ep in eps:
        row, nr = cache[ep], novel[ep]
        vec = []
        for feat in STRICT5:
            src = nr if feat.startswith("novel_") else row
            v = src[feat]
            vec.append(float(v) if v not in ("", "nan", "None") else np.nan)
        X.append(vec)
        y.append(int(float(row["label"])))
        ids.append(ep)
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    ids = np.asarray(ids, int)
    # median impute globally for clustering/noise (model still has its own imputer)
    col_med = np.nanmedian(X, axis=0)
    X_imp = X.copy()
    for j in range(X.shape[1]):
        m = ~np.isfinite(X_imp[:, j])
        X_imp[m, j] = col_med[j]
    return X, X_imp, y, ids


def make(C=1.0):
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C, max_iter=4000, class_weight="balanced", random_state=42
                ),
            ),
        ]
    )


def tune_C(X, y):
    counts = np.bincount(y)
    if counts.min() < 2 or len(y) < 6:
        return 1.0
    n_splits = max(2, min(4, int(counts.min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    best_C, best = 1.0, -1.0
    for C in C_GRID:
        accs = []
        for tr, te in cv.split(X, y):
            accs.append(accuracy_score(y[te], make(C).fit(X[tr], y[tr]).predict(X[te])))
        m = float(np.mean(accs))
        if m > best:
            best, best_C = m, C
    return best_C


def metrics(y, p):
    return {
        "acc": float(accuracy_score(y, p)),
        "bal": float(balanced_accuracy_score(y, p)),
        "f1": float(f1_score(y, p, zero_division=0)),
        "fail_recall": float(recall_score(y, p, pos_label=0, zero_division=0)),
        "n": int(len(y)),
        "n_fail": int((y == 0).sum()),
        "n_succ": int((y == 1).sum()),
        "majority": float(max(np.bincount(y, minlength=2)) / len(y)),
        "correct": int((y == p).sum()),
    }


def eval_split(X, y, train_idx, test_idx):
    if len(train_idx) < 4 or len(test_idx) < 1:
        return None
    if len(np.unique(y[train_idx])) < 2:
        return None
    C = tune_C(X[train_idx], y[train_idx])
    pred = make(C).fit(X[train_idx], y[train_idx]).predict(X[test_idx])
    m = metrics(y[test_idx], pred)
    m["C"] = C
    m["n_train"] = int(len(train_idx))
    # train-test mean feature distance (standardized on train)
    sc = StandardScaler().fit(X[train_idx])
    tr = sc.transform(X[train_idx])
    te = sc.transform(X[test_idx])
    m["mean_feat_l2"] = float(np.linalg.norm(te.mean(0) - tr.mean(0)))
    m["succ_rate_train"] = float(y[train_idx].mean())
    m["succ_rate_test"] = float(y[test_idx].mean())
    m["succ_rate_gap"] = abs(m["succ_rate_train"] - m["succ_rate_test"])
    return m


def summarize(rows, keys=("acc", "bal", "fail_recall", "mean_feat_l2", "succ_rate_gap")):
    if not rows:
        return {}
    out = {"n_reps": len(rows)}
    for k in keys:
        vals = np.array([r[k] for r in rows], float)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
        out[f"{k}_q05"] = float(np.quantile(vals, 0.05))
        out[f"{k}_q50"] = float(np.quantile(vals, 0.50))
        out[f"{k}_q95"] = float(np.quantile(vals, 0.95))
        out[f"{k}_min"] = float(vals.min())
        out[f"{k}_max"] = float(vals.max())
    out["majority_mean"] = float(np.mean([r["majority"] for r in rows]))
    return out


def stratified_indices(y, test_size, seed):
    sss = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    tr, te = next(sss.split(np.zeros(len(y)), y))
    return tr, te


def main():
    X, X_imp, y, ids = load_xy()
    n = len(y)
    print(f"N={n} success={int(y.sum())} fail={int((y==0).sum())}")

    # ---------- A. test-size sweep (stratified random) ----------
    size_rows = []
    size_summary = []
    # absolute test counts that keep both classes possible
    test_ns = [4, 6, 8, 10, 12, 16, 20, 24]
    n_reps = 80
    for n_te in test_ns:
        frac = n_te / n
        reps = []
        for seed in range(n_reps):
            tr, te = stratified_indices(y, frac, seed)
            # enforce exact-ish size: StratifiedShuffleSplit uses frac
            m = eval_split(X, y, tr, te)
            if m is None:
                continue
            m["protocol"] = "stratified_random"
            m["n_test_target"] = n_te
            m["seed"] = seed
            reps.append(m)
            size_rows.append(m)
        s = summarize(reps)
        s["protocol"] = "stratified_random"
        s["n_test_target"] = n_te
        s["test_frac"] = round(n_te / n, 4)
        size_summary.append(s)
        print(f"size n_te={n_te}: acc={s['acc_mean']:.3f}±{s['acc_std']:.3f} q05={s['acc_q05']:.3f}")

    # ---------- B. characteristic / distribution splits ----------
    char_summary = []
    char_rows = []

    # B1. their fixed test8
    te = np.array([i for i, e in enumerate(ids) if e in THEIR_TEST])
    tr = np.array([i for i in range(n) if i not in set(te)])
    m = eval_split(X, y, tr, te)
    m["protocol"] = "their_fixed_test8"
    m["n_test_target"] = 8
    char_rows.append(m)
    char_summary.append({**summarize([m]), "protocol": "their_fixed_test8", "n_test_target": 8})
    print("their_fixed_test8", m["acc"])

    # B2. episode-order early->late / late->early for several sizes
    order = np.argsort(ids)
    for n_te in (8, 12, 16, 24):
        # early train, late test
        te = order[-n_te:]
        tr = order[:-n_te]
        m = eval_split(X, y, tr, te)
        if m:
            m["protocol"] = "late_as_test"
            m["n_test_target"] = n_te
            char_rows.append(m)
            char_summary.append({**summarize([m]), "protocol": "late_as_test", "n_test_target": n_te})
        # late train, early test
        te = order[:n_te]
        tr = order[n_te:]
        m = eval_split(X, y, tr, te)
        if m:
            m["protocol"] = "early_as_test"
            m["n_test_target"] = n_te
            char_rows.append(m)
            char_summary.append({**summarize([m]), "protocol": "early_as_test", "n_test_target": n_te})

    # B3. KMeans dissimilar groups: hold out each cluster as test
    Z = StandardScaler().fit_transform(X_imp)
    for k in (3, 4, 5):
        lab = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(Z)
        reps = []
        for c in range(k):
            te = np.where(lab == c)[0]
            tr = np.where(lab != c)[0]
            m = eval_split(X, y, tr, te)
            if not m:
                continue
            m["protocol"] = f"kmeans_holdout_k{k}"
            m["n_test_target"] = int(len(te))
            m["cluster"] = int(c)
            reps.append(m)
            char_rows.append(m)
        if reps:
            s = summarize(reps)
            s["protocol"] = f"kmeans_holdout_k{k}"
            s["n_test_target"] = int(np.mean([r["n"] for r in reps]))
            char_summary.append(s)
            print(f"kmeans k={k}: acc={s['acc_mean']:.3f} min={s['acc_min']:.3f}")

    # B4. adversarial: pick test that maximizes feature mean distance (greedy)
    for n_te in (8, 12, 16):
        reps = []
        for seed in range(40):
            rng = np.random.default_rng(1000 + seed)
            # start with stratified pool then greedy swap to increase distance
            tr, te = stratified_indices(y, n_te / n, 2000 + seed)
            te = list(te)
            tr = list(tr)
            for _ in range(60):
                # try swap one train and one test of same label
                improved = False
                for _try in range(20):
                    i_te = int(rng.integers(0, len(te)))
                    lab = y[te[i_te]]
                    cand_tr = [j for j in tr if y[j] == lab]
                    if not cand_tr:
                        continue
                    j_tr = int(rng.choice(cand_tr))
                    new_te = te.copy()
                    new_tr = tr.copy()
                    new_te[i_te] = j_tr
                    new_tr.remove(j_tr)
                    new_tr.append(te[i_te])
                    sc = StandardScaler().fit(X_imp[new_tr])
                    d_old = np.linalg.norm(
                        sc.transform(X_imp[te]).mean(0) - sc.transform(X_imp[tr]).mean(0)
                    )
                    d_new = np.linalg.norm(
                        sc.transform(X_imp[new_te]).mean(0)
                        - sc.transform(X_imp[new_tr]).mean(0)
                    )
                    if d_new > d_old + 1e-6:
                        te, tr = new_te, new_tr
                        improved = True
                        break
                if not improved:
                    break
            m = eval_split(X, y, np.array(tr), np.array(te))
            if m:
                m["protocol"] = "adversarial_dissimilar"
                m["n_test_target"] = n_te
                m["seed"] = seed
                reps.append(m)
                char_rows.append(m)
        s = summarize(reps)
        s["protocol"] = "adversarial_dissimilar"
        s["n_test_target"] = n_te
        char_summary.append(s)
        print(
            f"adversarial n_te={n_te}: acc={s['acc_mean']:.3f} q05={s['acc_q05']:.3f} dist={s['mean_feat_l2_mean']:.3f}"
        )

    # B5. label-composition stress: force test to be fail-heavy or success-heavy
    fail_idx = np.where(y == 0)[0]
    succ_idx = np.where(y == 1)[0]
    for n_te, n_fail_te in [(8, 6), (8, 2), (12, 9), (12, 3), (16, 12), (16, 4)]:
        n_succ_te = n_te - n_fail_te
        if n_fail_te > len(fail_idx) or n_succ_te > len(succ_idx):
            continue
        reps = []
        for seed in range(40):
            rng = np.random.default_rng(3000 + seed)
            te_f = rng.choice(fail_idx, size=n_fail_te, replace=False)
            te_s = rng.choice(succ_idx, size=n_succ_te, replace=False)
            te = np.concatenate([te_f, te_s])
            tr = np.array([i for i in range(n) if i not in set(te)])
            m = eval_split(X, y, tr, te)
            if m:
                tag = "fail_heavy_test" if n_fail_te > n_succ_te else "succ_heavy_test"
                m["protocol"] = tag
                m["n_test_target"] = n_te
                m["n_fail_target"] = n_fail_te
                m["seed"] = seed
                reps.append(m)
                char_rows.append(m)
        s = summarize(reps)
        tag = "fail_heavy_test" if n_fail_te > n_succ_te else "succ_heavy_test"
        s["protocol"] = tag
        s["n_test_target"] = n_te
        s["n_fail_target"] = n_fail_te
        char_summary.append(s)
        print(f"{tag} n_te={n_te} n_fail={n_fail_te}: acc={s['acc_mean']:.3f}")

    # B6. test-only feature noise (train clean)
    for n_te in (8, 16):
        for sigma in (0.25, 0.5, 1.0, 1.5):
            reps = []
            for seed in range(40):
                tr, te = stratified_indices(y, n_te / n, 4000 + seed)
                C = tune_C(X[tr], y[tr])
                model = make(C).fit(X[tr], y[tr])
                # noise in standardized space of train
                sc = StandardScaler().fit(X_imp[tr])
                te_std = sc.transform(X_imp[te])
                noise = RNG.normal(0, sigma, size=te_std.shape)
                # reinject via inverse? model has own scaler on raw X.
                # Instead add noise proportional to train std on raw features.
                std = X_imp[tr].std(axis=0, ddof=1)
                std[std < 1e-8] = 1.0
                X_te = X[te].copy()
                # fill nan first for noise add
                for j in range(X_te.shape[1]):
                    msk = ~np.isfinite(X_te[:, j])
                    X_te[msk, j] = np.nanmedian(X[tr, j])
                X_te = X_te + RNG.normal(0, sigma, size=X_te.shape) * std
                pred = model.predict(X_te)
                m = metrics(y[te], pred)
                m["C"] = C
                m["n_train"] = int(len(tr))
                m["protocol"] = "test_feature_noise"
                m["n_test_target"] = n_te
                m["noise_sigma"] = sigma
                m["mean_feat_l2"] = float("nan")
                m["succ_rate_gap"] = abs(float(y[tr].mean()) - float(y[te].mean()))
                m["succ_rate_train"] = float(y[tr].mean())
                m["succ_rate_test"] = float(y[te].mean())
                reps.append(m)
                char_rows.append(m)
            s = summarize(reps, keys=("acc", "bal", "fail_recall", "succ_rate_gap"))
            s["protocol"] = "test_feature_noise"
            s["n_test_target"] = n_te
            s["noise_sigma"] = sigma
            char_summary.append(s)
            print(f"noise σ={sigma} n_te={n_te}: acc={s['acc_mean']:.3f}")

    # B7. hard vs easy test by univariate score difficulty
    # use distance to class means on train; pick hardest/easiest test episodes
    for n_te in (8, 12, 16):
        for mode in ("hard_test", "easy_test"):
            reps = []
            for seed in range(40):
                # first take a large candidate pool stratified, then pick hardest among pool
                tr0, pool = stratified_indices(y, max(n_te * 2, 16) / n, 5000 + seed)
                # fit means on remaining train after selecting test from pool
                # score each pool point by |p-0.5| of a quick LogReg on complement
                complement = np.array([i for i in range(n) if i not in set(pool)])
                if len(np.unique(y[complement])) < 2:
                    continue
                C = tune_C(X[complement], y[complement])
                clf = make(C).fit(X[complement], y[complement])
                proba = clf.predict_proba(X[pool])[:, 1]
                conf = np.abs(proba - 0.5)
                # preserve class counts roughly: pick per class
                pool_fail = [i for i, idx in enumerate(pool) if y[idx] == 0]
                pool_succ = [i for i, idx in enumerate(pool) if y[idx] == 1]
                n_fail = int(round(n_te * (y == 0).mean()))
                n_fail = min(max(n_fail, 1), len(pool_fail), n_te - 1)
                n_succ = n_te - n_fail
                if n_succ > len(pool_succ):
                    continue
                order_f = np.argsort(conf[pool_fail])  # low conf = hard
                order_s = np.argsort(conf[pool_succ])
                if mode == "hard_test":
                    take_f = [pool_fail[i] for i in order_f[:n_fail]]
                    take_s = [pool_succ[i] for i in order_s[:n_succ]]
                else:
                    take_f = [pool_fail[i] for i in order_f[-n_fail:]]
                    take_s = [pool_succ[i] for i in order_s[-n_succ:]]
                te = np.array([pool[i] for i in take_f + take_s])
                tr = np.array([i for i in range(n) if i not in set(te)])
                m = eval_split(X, y, tr, te)
                if m:
                    m["protocol"] = mode
                    m["n_test_target"] = n_te
                    m["seed"] = seed
                    reps.append(m)
                    char_rows.append(m)
            if reps:
                s = summarize(reps)
                s["protocol"] = mode
                s["n_test_target"] = n_te
                char_summary.append(s)
                print(f"{mode} n_te={n_te}: acc={s['acc_mean']:.3f} q05={s['acc_q05']:.3f}")

    # write artifacts
    def write_csv(path, rows):
        if not rows:
            return
        keys = sorted({k for r in rows for k in r})
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow(r)

    write_csv(OUT / "size_sweep_raw.csv", size_rows)
    write_csv(OUT / "size_sweep_summary.csv", size_summary)
    write_csv(OUT / "characteristic_raw.csv", char_rows)
    write_csv(OUT / "characteristic_summary.csv", char_summary)

    payload = {
        "features": STRICT5,
        "n_episodes": int(n),
        "label_counts": {"success": int(y.sum()), "fail": int((y == 0).sum())},
        "size_sweep": size_summary,
        "characteristic": char_summary,
        "notes": [
            "Model: LogReg L2 balanced + StandardScaler; C tuned on train only.",
            "strict5 list is historically soft-leaky on these 48; this measures sensitivity to split size/character, not external generalization.",
            "CSV bytes may differ from other-team hashes; episode IDs/labels match.",
        ],
    }
    (OUT / "strict5_split_stress_summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
