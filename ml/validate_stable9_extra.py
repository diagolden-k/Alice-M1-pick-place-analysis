"""Extra stable9 validation without new episodes.

Removes / quantifies soft leakage and stress-tests the fixed stable9 list:

1. Nested stability selection (rebuild "stable" features on TRAIN only each fold)
2. Bootstrap optimism (.632) on fixed stable9
3. Leave-one-feature-out (LOFO) / single-feature LOO baselines
4. Adversarial dissimilar splits (maximize train–test mean cosine distance)
5. Feature-noise robustness curve
6. Prediction-stability under bootstrap-trained models
7. Episode-order (temporal proxy) split: early vs late episode IDs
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
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import (
    LeaveOneOut,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "outputs" / "stable9_extra_validation"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
POOLS = ROOT / "ml" / "outputs" / "expanded_physics_pool" / "pool_definitions.json"
STABLE = ROOT / "ml" / "outputs" / "stable_features_tvt" / "stable_feature_list.json"

RANDOM_STATE = 42
C = 1.0
N_BOOT = 200
N_NESTED_SUBSETS = 20
NESTED_FRAC = 0.70
TOP_K = 9
CORR_THR = 0.70
MIN_SEL_FREQ = 0.60
N_ADV = 40
NOISE_LEVELS = [0.0, 0.1, 0.25, 0.5, 1.0, 1.5]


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


def corr_prune_topk(X: np.ndarray, d: np.ndarray, k: int, thr: float) -> list[int]:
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
    return kept


def select_stable_on_train(
    X_pool: np.ndarray,
    y: np.ndarray,
    n_subsets: int = N_NESTED_SUBSETS,
    frac: float = NESTED_FRAC,
    k: int = TOP_K,
    min_freq: float = MIN_SEL_FREQ,
    seed: int = 0,
) -> list[int]:
    """Subset-stability selection using TRAIN rows only."""
    n, p = X_pool.shape
    counts = np.zeros(p, dtype=float)
    sss = StratifiedShuffleSplit(
        n_splits=n_subsets, train_size=frac, random_state=seed
    )
    n_ok = 0
    for idx, _ in sss.split(X_pool, y):
        ys = y[idx]
        if len(np.unique(ys)) < 2:
            continue
        Xs = X_pool[idx]
        d = np.array([cohens_d_abs(Xs[:, j], ys) for j in range(p)])
        kept = corr_prune_topk(Xs, d, k=k, thr=CORR_THR)
        counts[kept] += 1
        n_ok += 1
    if n_ok == 0:
        d = np.array([cohens_d_abs(X_pool[:, j], y) for j in range(p)])
        return corr_prune_topk(X_pool, d, k=k, thr=CORR_THR)
    freq = counts / n_ok
    # Prefer features meeting min_freq; if fewer than k, fill by freq then |d|
    d_full = np.array([cohens_d_abs(X_pool[:, j], y) for j in range(p)])
    order = np.argsort(-freq * 1e6 - d_full)  # freq primary
    stable = [int(j) for j in order if freq[j] >= min_freq]
    if len(stable) >= k:
        return stable[:k]
    # fill
    for j in order:
        if int(j) not in stable:
            stable.append(int(j))
        if len(stable) >= k:
            break
    return stable[:k]


def load_data():
    pools = json.loads(POOLS.read_text(encoding="utf-8"))
    stable = json.loads(STABLE.read_text(encoding="utf-8"))["features"]
    raw = pd.read_csv(CACHE)
    df = raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    pool40 = [c for c in pools["pool40"] if c in df.columns]
    stable9 = [c for c in stable if c in df.columns]
    assert len(pool40) == 40 and len(stable9) == 9
    y = df["label"].to_numpy(int)
    episodes = df["episode"].to_numpy(int)
    X40 = df[pool40].to_numpy(float)
    X9 = df[stable9].to_numpy(float)
    return df, y, episodes, X40, X9, pool40, stable9


def oof_fixed(X, y, cv) -> tuple[np.ndarray, dict]:
    pred = np.zeros(len(y), dtype=int)
    for tr, te in cv.split(X, y):
        pipe = make_pipe()
        pipe.fit(X[tr], y[tr])
        pred[te] = pipe.predict(X[te])
    return pred, {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def nested_stability_oof(X_pool, y, names, cv) -> dict:
    pred = np.zeros(len(y), dtype=int)
    selected_sets = []
    fold_rows = []
    for fold_i, (tr, te) in enumerate(cv.split(X_pool, y)):
        idx = select_stable_on_train(
            X_pool[tr], y[tr], seed=RANDOM_STATE + fold_i * 17
        )
        selected_sets.append({names[j] for j in idx})
        pipe = make_pipe()
        pipe.fit(X_pool[tr][:, idx], y[tr])
        pred[te] = pipe.predict(X_pool[te][:, idx])
        fold_rows.append(
            {
                "fold": fold_i,
                "n_train": int(len(tr)),
                "n_test": int(len(te)),
                "features": [names[j] for j in idx],
                "test_acc": float(accuracy_score(y[te], pred[te])),
            }
        )
    jacc = []
    for i in range(len(selected_sets)):
        for j in range(i + 1, len(selected_sets)):
            a, b = selected_sets[i], selected_sets[j]
            jacc.append(len(a & b) / max(1, len(a | b)))
    inter = set.intersection(*selected_sets) if selected_sets else set()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "feature_jaccard": float(np.mean(jacc) if jacc else 1.0),
        "stable_intersection": sorted(inter),
        "folds": fold_rows,
        "pred": pred,
    }


def bootstrap_632(X, y, n_boot: int = N_BOOT) -> dict:
    """Efron .632 optimism correction using bootstrap training sets."""
    n = len(y)
    rng = np.random.default_rng(RANDOM_STATE)
    # apparent (train on all, test on all)
    pipe = make_pipe()
    pipe.fit(X, y)
    apparent = float(accuracy_score(y, pipe.predict(X)))

    # leave-one-out bootstrap error: for each i, average predictions from boots not containing i
    err_loo_boot = np.full(n, np.nan)
    hits = np.zeros(n, dtype=int)
    correct = np.zeros(n, dtype=float)
    for b in range(n_boot):
        boot_idx = rng.integers(0, n, size=n)
        oob = np.setdiff1d(np.arange(n), np.unique(boot_idx), assume_unique=False)
        if len(oob) == 0 or len(np.unique(y[boot_idx])) < 2:
            continue
        pipe = make_pipe()
        pipe.fit(X[boot_idx], y[boot_idx])
        pred = pipe.predict(X[oob])
        for i, p in zip(oob, pred):
            hits[i] += 1
            correct[i] += float(p == y[i])
    mask = hits > 0
    err_loo_boot[mask] = 1.0 - (correct[mask] / hits[mask])
    # for never-OOB (rare), fall back to apparent error contribution
    err_loo_boot[~mask] = 1.0 - apparent
    e0 = float(np.mean(err_loo_boot))
    # .632 estimator of error; accuracy = 1 - err
    err_632 = 0.368 * (1.0 - apparent) + 0.632 * e0
    # .632+ with relative overfitting rate (simplified)
    gamma = 0.5  # no-info rate approx for balanced-ish binary; refine below
    # no-information error: predict with shuffled labels on same features fit
    null_errs = []
    for _ in range(50):
        yp = y.copy()
        rng.shuffle(yp)
        pipe = make_pipe()
        pipe.fit(X, yp)
        null_errs.append(1.0 - accuracy_score(y, pipe.predict(X)))  # vs true y? no-info uses rate
    # classic no-info rate: expected error if pred independent of y
    p1 = float(np.mean(y == 1))
    # with class_weight predictions tend toward balanced; use empirical pred rate
    pipe = make_pipe()
    pipe.fit(X, y)
    pred_rate = float(np.mean(pipe.predict(X) == 1))
    gamma = p1 * (1 - pred_rate) + (1 - p1) * pred_rate
    r = ((1.0 - apparent) - e0) / (gamma - e0) if (gamma - e0) != 0 else 0.0
    r = float(np.clip(r, 0.0, 1.0))
    w = 0.632 / (1.0 - 0.368 * r)
    err_632p = (1.0 - w) * (1.0 - apparent) + w * e0
    return {
        "apparent_acc": apparent,
        "loo_bootstrap_acc": float(1.0 - e0),
        "acc_632": float(1.0 - err_632),
        "acc_632plus": float(1.0 - err_632p),
        "relative_overfitting_r": r,
        "noinfo_error_gamma": float(gamma),
        "n_boot": n_boot,
        "mean_oob_hits": float(hits.mean()),
    }


def lofo_loo(X, y, names) -> pd.DataFrame:
    cv = LeaveOneOut()
    # full
    _, full = oof_fixed(X, y, cv)
    rows = [
        {
            "dropped": "(none)",
            "accuracy": full["accuracy"],
            "f1": full["f1"],
            "delta_acc": 0.0,
        }
    ]
    for j, name in enumerate(names):
        keep = [i for i in range(len(names)) if i != j]
        _, m = oof_fixed(X[:, keep], y, cv)
        rows.append(
            {
                "dropped": name,
                "accuracy": m["accuracy"],
                "f1": m["f1"],
                "delta_acc": float(m["accuracy"] - full["accuracy"]),
            }
        )
    # single-feature baselines
    uni = []
    for j, name in enumerate(names):
        _, m = oof_fixed(X[:, [j]], y, cv)
        uni.append({"feature": name, "loo_acc": m["accuracy"], "loo_f1": m["f1"]})
    return pd.DataFrame(rows), pd.DataFrame(uni)


def adversarial_splits(X, y, n_splits: int = N_ADV) -> pd.DataFrame:
    """Repeatedly pick stratified 30% test maximizing mean cosine distance to train."""
    Xi = StandardScaler().fit_transform(impute_cols(X))
    # row L2 normalize for cosine
    norms = np.linalg.norm(Xi, axis=1, keepdims=True) + 1e-12
    Xu = Xi / norms
    n = len(y)
    test_size = max(0.25, min(0.35, 12 / n))
    rows = []
    # random baseline splits
    sss = StratifiedShuffleSplit(
        n_splits=n_splits, test_size=test_size, random_state=RANDOM_STATE
    )
    for seed, (tr, te) in enumerate(sss.split(X, y)):
        # mean cosine distance = 1 - mean cosine sim between each test and nearest? use mean cross
        sim = Xu[te] @ Xu[tr].T
        mean_cos = float(sim.mean())
        pipe = make_pipe()
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        rows.append(
            {
                "kind": "random_stratified",
                "seed": seed,
                "mean_cosine": mean_cos,
                "test_acc": float(accuracy_score(y[te], pred)),
                "test_f1": float(f1_score(y[te], pred, zero_division=0)),
            }
        )

    # adversarial: among many candidates, keep most dissimilar
    rng = np.random.default_rng(0)
    cand_rows = []
    for seed in range(n_splits * 8):
        sss1 = StratifiedShuffleSplit(
            n_splits=1, test_size=test_size, random_state=int(rng.integers(0, 1_000_000))
        )
        tr, te = next(sss1.split(X, y))
        sim = Xu[te] @ Xu[tr].T
        mean_cos = float(sim.mean())
        cand_rows.append((mean_cos, tr, te, seed))
    cand_rows.sort(key=lambda t: t[0])  # smallest cosine = most dissimilar
    for mean_cos, tr, te, seed in cand_rows[:n_splits]:
        pipe = make_pipe()
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        rows.append(
            {
                "kind": "adversarial_dissimilar",
                "seed": int(seed),
                "mean_cosine": mean_cos,
                "test_acc": float(accuracy_score(y[te], pred)),
                "test_f1": float(f1_score(y[te], pred, zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def noise_robustness(X, y, levels=NOISE_LEVELS, n_rep: int = 30) -> pd.DataFrame:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    Xi = impute_cols(X)
    # scale noise relative to feature std
    std = Xi.std(axis=0, ddof=1)
    std[std < 1e-12] = 1.0
    rows = []
    rng = np.random.default_rng(RANDOM_STATE)
    for level in levels:
        accs = []
        for rep in range(n_rep):
            noise = rng.normal(0.0, 1.0, size=Xi.shape) * (level * std)
            Xn = Xi + noise
            pred = np.zeros(len(y), dtype=int)
            for tr, te in cv.split(Xn, y):
                pipe = make_pipe()
                pipe.fit(Xn[tr], y[tr])
                pred[te] = pipe.predict(Xn[te])
            accs.append(accuracy_score(y, pred))
        rows.append(
            {
                "noise_sigma_mult": level,
                "cv5_acc_mean": float(np.mean(accs)),
                "cv5_acc_std": float(np.std(accs)),
            }
        )
    return pd.DataFrame(rows)


def prediction_stability(X, y, n_boot: int = 100) -> dict:
    """For each episode, fraction of bootstrap models (trained w/o requiring OOB) agreeing."""
    n = len(y)
    rng = np.random.default_rng(RANDOM_STATE)
    # Hold out each point via OOB-style: train on bootstrap, predict all; accumulate for OOB only
    votes_success = np.zeros(n, dtype=float)
    votes_total = np.zeros(n, dtype=float)
    for _ in range(n_boot):
        boot_idx = rng.integers(0, n, size=n)
        oob = np.setdiff1d(np.arange(n), np.unique(boot_idx))
        if len(oob) == 0 or len(np.unique(y[boot_idx])) < 2:
            continue
        pipe = make_pipe()
        pipe.fit(X[boot_idx], y[boot_idx])
        pred = pipe.predict(X[oob])
        for i, p in zip(oob, pred):
            votes_total[i] += 1
            votes_success[i] += float(p == 1)
    # agreement = max(p, 1-p) when enough votes
    frac1 = np.divide(
        votes_success, votes_total, out=np.full(n, np.nan), where=votes_total > 0
    )
    agree = np.maximum(frac1, 1.0 - frac1)
    # also compare majority-vote OOB pred to true label
    maj = (frac1 >= 0.5).astype(float)
    mask = votes_total >= 10
    return {
        "mean_vote_agreement": float(np.nanmean(agree[mask])),
        "frac_episodes_agreement_ge_0.8": float(np.mean(agree[mask] >= 0.8)),
        "oob_majority_acc": float(accuracy_score(y[mask], maj[mask])),
        "n_episodes_scored": int(mask.sum()),
        "per_episode": [
            {
                "i": int(i),
                "votes": int(votes_total[i]),
                "p_success_vote": float(frac1[i]) if votes_total[i] else None,
                "agreement": float(agree[i]) if votes_total[i] else None,
            }
            for i in range(n)
        ],
    }


def episode_order_split(X, y, episodes) -> dict:
    """Proxy temporal split: train on earlier episode IDs, test on later (and reverse)."""
    order = np.argsort(episodes)
    n = len(y)
    cut = n // 2
    results = {}
    for name, tr_slice, te_slice in [
        ("train_early_test_late", order[:cut], order[cut:]),
        ("train_late_test_early", order[cut:], order[:cut]),
    ]:
        tr, te = tr_slice, te_slice
        # if a split lacks a class, skip
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            results[name] = {"accuracy": None, "note": "degenerate class split"}
            continue
        pipe = make_pipe()
        pipe.fit(X[tr], y[tr])
        pred = pipe.predict(X[te])
        results[name] = {
            "accuracy": float(accuracy_score(y[te], pred)),
            "f1": float(f1_score(y[te], pred, zero_division=0)),
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "train_success_rate": float(y[tr].mean()),
            "test_success_rate": float(y[te].mean()),
        }
    return results


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, y, episodes, X40, X9, pool40, stable9 = load_data()
    print(f"N={len(y)} stable9={len(stable9)} pool40={len(pool40)}")

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    loo = LeaveOneOut()

    # 1) Fixed stable9 baselines
    print("\n[1] Fixed stable9 OOF")
    pred5, m5 = oof_fixed(X9, y, cv5)
    pred_loo, m_loo = oof_fixed(X9, y, loo)
    print(f"  5-fold={m5['accuracy']:.3f} LOO={m_loo['accuracy']:.3f}")

    # 2) Nested stability (removes soft leakage of the list)
    print("\n[2] Nested stability selection from pool40")
    nested5 = nested_stability_oof(X40, y, pool40, cv5)
    nested_loo = nested_stability_oof(X40, y, pool40, loo)
    print(
        f"  nested 5-fold={nested5['accuracy']:.3f} "
        f"LOO={nested_loo['accuracy']:.3f} "
        f"fold Jaccard={nested5['feature_jaccard']:.3f}"
    )
    print(f"  intersection features: {nested5['stable_intersection']}")
    soft_delta_5 = m5["accuracy"] - nested5["accuracy"]
    soft_delta_loo = m_loo["accuracy"] - nested_loo["accuracy"]

    # Overlap of nested fold features with global stable9
    overlap_rates = []
    for fr in nested5["folds"]:
        overlap_rates.append(len(set(fr["features"]) & set(stable9)) / len(fr["features"]))
    mean_overlap = float(np.mean(overlap_rates))

    # 3) Bootstrap .632
    print("\n[3] Bootstrap .632")
    boot = bootstrap_632(X9, y, n_boot=N_BOOT)
    print(
        f"  apparent={boot['apparent_acc']:.3f} "
        f"loo-boot={boot['loo_bootstrap_acc']:.3f} "
        f".632={boot['acc_632']:.3f} "
        f".632+={boot['acc_632plus']:.3f}"
    )

    # 4) LOFO + univariate
    print("\n[4] LOFO / univariate")
    lofo, uni = lofo_loo(X9, y, stable9)
    lofo.to_csv(OUT / "lofo_loo.csv", index=False)
    uni.sort_values("loo_acc", ascending=False).to_csv(OUT / "univariate_loo.csv", index=False)
    print(lofo.sort_values("delta_acc").head(5).to_string(index=False))

    # 5) Adversarial splits
    print("\n[5] Adversarial dissimilar splits")
    adv = adversarial_splits(X9, y, n_splits=N_ADV)
    adv.to_csv(OUT / "adversarial_splits.csv", index=False)
    adv_sum = (
        adv.groupby("kind")[["test_acc", "mean_cosine"]]
        .agg(["mean", "std", "min"])
        .reset_index()
    )
    print(adv.groupby("kind")["test_acc"].agg(["mean", "std", "min"]).to_string())

    # 6) Noise robustness
    print("\n[6] Noise robustness")
    noise = noise_robustness(X9, y)
    noise.to_csv(OUT / "noise_robustness.csv", index=False)
    print(noise.to_string(index=False))

    # 7) Prediction stability
    print("\n[7] Prediction stability")
    stab = prediction_stability(X9, y, n_boot=150)
    print(
        f"  mean agreement={stab['mean_vote_agreement']:.3f} "
        f"frac>=0.8={stab['frac_episodes_agreement_ge_0.8']:.3f} "
        f"oob maj acc={stab['oob_majority_acc']:.3f}"
    )

    # 8) Episode-order split
    print("\n[8] Episode-order split")
    temporal = episode_order_split(X9, y, episodes)
    print(json.dumps(temporal, indent=2))

    summary = {
        "n": int(len(y)),
        "stable9": stable9,
        "fixed_stable9": {
            "cv5_acc": m5["accuracy"],
            "cv5_f1": m5["f1"],
            "loo_acc": m_loo["accuracy"],
            "loo_f1": m_loo["f1"],
        },
        "nested_stability_from_pool40": {
            "cv5_acc": nested5["accuracy"],
            "cv5_f1": nested5["f1"],
            "loo_acc": nested_loo["accuracy"],
            "loo_f1": nested_loo["f1"],
            "feature_jaccard_cv5": nested5["feature_jaccard"],
            "intersection_features_cv5": nested5["stable_intersection"],
            "mean_overlap_with_global_stable9": mean_overlap,
            "soft_leakage_delta_cv5": float(soft_delta_5),
            "soft_leakage_delta_loo": float(soft_delta_loo),
            "folds": nested5["folds"],
        },
        "bootstrap_632": boot,
        "adversarial": {
            k: {
                "test_acc_mean": float(g["test_acc"].mean()),
                "test_acc_std": float(g["test_acc"].std()),
                "test_acc_min": float(g["test_acc"].min()),
                "mean_cosine_mean": float(g["mean_cosine"].mean()),
            }
            for k, g in adv.groupby("kind")
        },
        "noise_robustness": noise.to_dict(orient="records"),
        "prediction_stability": {
            k: stab[k]
            for k in (
                "mean_vote_agreement",
                "frac_episodes_agreement_ge_0.8",
                "oob_majority_acc",
                "n_episodes_scored",
            )
        },
        "episode_order_split": temporal,
        "lofo_worst_drops": lofo.sort_values("delta_acc")
        .head(5)
        .to_dict(orient="records"),
        "univariate_top": uni.sort_values("loo_acc", ascending=False)
        .head(5)
        .to_dict(orient="records"),
        "verdict": None,
    }

    # Verdict logic
    notes = []
    if soft_delta_5 > 0.05 or soft_delta_loo > 0.05:
        notes.append(
            f"soft leakage material: fixed−nested Δacc "
            f"5fold={soft_delta_5:.3f}, LOO={soft_delta_loo:.3f}"
        )
    else:
        notes.append(
            f"soft leakage small: fixed−nested Δacc "
            f"5fold={soft_delta_5:.3f}, LOO={soft_delta_loo:.3f}"
        )
    adv_mean = summary["adversarial"]["adversarial_dissimilar"]["test_acc_mean"]
    rand_mean = summary["adversarial"]["random_stratified"]["test_acc_mean"]
    notes.append(
        f"adversarial dissimilar TVT-like Acc={adv_mean:.3f} vs random={rand_mean:.3f}"
    )
    notes.append(
        f"bootstrap .632 Acc={boot['acc_632']:.3f}, .632+={boot['acc_632plus']:.3f} "
        f"(apparent={boot['apparent_acc']:.3f})"
    )
    if nested5["accuracy"] >= 0.75 and boot["acc_632"] >= 0.75:
        verdict = "stable9_signal_holds_under_extra_stress"
    elif nested5["accuracy"] >= 0.65:
        verdict = "stable9_signal_present_but_optimistic_list"
    else:
        verdict = "stable9_weak_after_nested_correction"
    summary["verdict"] = verdict
    summary["notes"] = notes

    (OUT / "stable9_extra_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    pd.DataFrame(nested5["folds"]).to_csv(OUT / "nested_stability_folds.csv", index=False)

    # Plots
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    # bar: fixed vs nested
    axes[0].bar(
        [0, 1, 2, 3],
        [
            m5["accuracy"],
            nested5["accuracy"],
            m_loo["accuracy"],
            nested_loo["accuracy"],
        ],
        color=["#4C78A8", "#E45756", "#4C78A8", "#E45756"],
    )
    axes[0].set_xticks([0, 1, 2, 3])
    axes[0].set_xticklabels(
        ["fixed\n5fold", "nested\n5fold", "fixed\nLOO", "nested\nLOO"], fontsize=8
    )
    axes[0].set_ylim(0.5, 1.0)
    axes[0].axhline(0.5625, color="gray", ls="--", lw=1)
    axes[0].set_title("Soft-leakage check")
    axes[0].set_ylabel("Accuracy")

    # adversarial box
    data = [
        adv.loc[adv.kind == "random_stratified", "test_acc"],
        adv.loc[adv.kind == "adversarial_dissimilar", "test_acc"],
    ]
    axes[1].boxplot(data, patch_artist=True)
    axes[1].set_xticks([1, 2])
    axes[1].set_xticklabels(["random", "adversarial"])
    axes[1].set_title("Split stress (stable9)")
    axes[1].set_ylabel("Test Acc")
    axes[1].set_ylim(0.3, 1.05)

    axes[2].plot(noise["noise_sigma_mult"], noise["cv5_acc_mean"], "-o", color="#54A24B")
    axes[2].fill_between(
        noise["noise_sigma_mult"],
        noise["cv5_acc_mean"] - noise["cv5_acc_std"],
        noise["cv5_acc_mean"] + noise["cv5_acc_std"],
        color="#54A24B",
        alpha=0.2,
    )
    axes[2].axhline(0.5625, color="gray", ls="--", lw=1)
    axes[2].set_xlabel("Noise σ × feature std")
    axes[2].set_ylabel("5-fold Acc")
    axes[2].set_title("Feature-noise robustness")
    fig.tight_layout()
    fig.savefig(OUT / "stable9_extra_validation.png", dpi=150)
    plt.close(fig)

    # Report
    lines = [
        "# Extra stable9 validation (no new data)",
        "",
        f"Verdict: **{verdict}**",
        "",
        "## Why these checks",
        "",
        "외부 holdout가 없을 때 stable9의 soft leakage·낙관 편향·분포 이동·피처 의존성을 같은 48 에피소드만으로 압박 테스트.",
        "",
        "## 1. Nested stability (soft leakage 제거)",
        "",
        "각 fold의 **train에서만** subset-stability로 9개 재선택 → test 평가.",
        "",
        f"- Fixed stable9: 5-fold **{m5['accuracy']:.3f}**, LOO **{m_loo['accuracy']:.3f}**",
        f"- Nested reselect: 5-fold **{nested5['accuracy']:.3f}**, LOO **{nested_loo['accuracy']:.3f}**",
        f"- Soft-leakage Δ (fixed−nested): 5-fold **{soft_delta_5:.3f}**, LOO **{soft_delta_loo:.3f}**",
        f"- Nested fold feature Jaccard: **{nested5['feature_jaccard']:.3f}**",
        f"- Mean overlap with global stable9: **{mean_overlap:.3f}**",
        f"- CV5 intersection features: {nested5['stable_intersection']}",
        "",
        "## 2. Bootstrap .632 / .632+",
        "",
        f"- Apparent Acc: **{boot['apparent_acc']:.3f}**",
        f"- LOO-bootstrap Acc: **{boot['loo_bootstrap_acc']:.3f}**",
        f"- .632 Acc: **{boot['acc_632']:.3f}**",
        f"- .632+ Acc: **{boot['acc_632plus']:.3f}** (r={boot['relative_overfitting_r']:.3f})",
        "",
        "## 3. LOFO / univariate LOO",
        "",
        "### Drop one feature",
        lofo.to_string(index=False),
        "",
        "### Single-feature LOO",
        uni.sort_values("loo_acc", ascending=False).to_string(index=False),
        "",
        "## 4. Adversarial dissimilar splits",
        "",
        adv.groupby("kind")["test_acc"].agg(["mean", "std", "min"]).to_string(),
        "",
        "## 5. Feature-noise robustness",
        "",
        noise.to_string(index=False),
        "",
        "## 6. Prediction stability (bootstrap OOB votes)",
        "",
        f"- Mean vote agreement: **{stab['mean_vote_agreement']:.3f}**",
        f"- Frac episodes agreement≥0.8: **{stab['frac_episodes_agreement_ge_0.8']:.3f}**",
        f"- OOB majority Acc: **{stab['oob_majority_acc']:.3f}**",
        "",
        "## 7. Episode-order split (temporal proxy)",
        "",
        "```json",
        json.dumps(temporal, indent=2),
        "```",
        "",
        "## Notes",
        "",
    ]
    for n in notes:
        lines.append(f"- {n}")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `stable9_extra_summary.json`",
            "- `nested_stability_folds.csv`",
            "- `lofo_loo.csv`, `univariate_loo.csv`",
            "- `adversarial_splits.csv`",
            "- `noise_robustness.csv`",
            "- `stable9_extra_validation.png`",
        ]
    )
    (OUT / "stable9_extra_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT / 'stable9_extra_report.md'}")
    print("VERDICT:", verdict)


if __name__ == "__main__":
    main()
