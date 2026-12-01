"""Fair comparison of fixed17 / pool40 / stable9 (no optimistic full-data top-|d|).

Protocols (same for every feature set):
  1. Stratified 5-fold OOF
  2. Leave-one-out OOF
  3. Repeated Train/Val/Test 60/20/20 (C tuned on val only; n=40)
  4. Label-permutation null on 5-fold accuracy
  5. Dissimilar group split (KMeans groups on standardized pool40; GroupKFold)

Feature-set modes:
  - fixed17: pre-specified physics-17, all features used
  - pool40_fixed: pre-specified physics-40, all features used
  - pool40_honest15: each train fold re-selects top-15 |d| with |r|<0.70 prune
  - stable9: subset-stable 9 features (fixed list; soft leakage caveat noted)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import (
    GroupKFold,
    LeaveOneOut,
    StratifiedKFold,
    StratifiedShuffleSplit,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "outputs" / "feature_set_validation"
FEAT = ROOT / "viz" / "outputs" / "episode_phase_features.csv"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
POOLS = ROOT / "ml" / "outputs" / "expanded_physics_pool" / "pool_definitions.json"
STABLE = ROOT / "ml" / "outputs" / "stable_features_tvt" / "stable_feature_list.json"

RANDOM_STATE = 42
N_TVT = 40
N_PERM = 200
C_GRID = [0.1, 0.3, 1.0, 3.0, 10.0]


def make_pipe(model: str, C: float = 1.0) -> Pipeline:
    if model == "logreg":
        clf = LogisticRegression(
            C=C, max_iter=5000, class_weight="balanced", random_state=RANDOM_STATE
        )
    elif model == "svm_rbf":
        clf = SVC(
            C=C,
            gamma="scale",
            kernel="rbf",
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(model)
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", clf),
        ]
    )


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return 0.0
    sp = np.sqrt(
        ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
        / (len(a) + len(b) - 2)
    )
    if sp == 0:
        return 0.0
    return float((a.mean() - b.mean()) / sp)


def select_topk_corr(
    X: np.ndarray, y: np.ndarray, k: int = 15, corr_max: float = 0.70
) -> list[int]:
    """Train-only |Cohen's d| ranking with greedy |r| prune."""
    n_feat = X.shape[1]
    ds = np.array(
        [
            abs(cohens_d(X[y == 1, j], X[y == 0, j]))
            for j in range(n_feat)
        ]
    )
    order = np.argsort(-ds)
    # pairwise abs corr on imputed train matrix
    Xi = SimpleImputer(strategy="median").fit_transform(X)
    selected: list[int] = []
    for j in order:
        if len(selected) >= k:
            break
        ok = True
        for s in selected:
            r = np.corrcoef(Xi[:, j], Xi[:, s])[0, 1]
            if np.isfinite(r) and abs(r) >= corr_max:
                ok = False
                break
        if ok:
            selected.append(int(j))
    if not selected:
        selected = order[:k].tolist()
    return selected


def metrics(y_true, y_pred, y_prob=None) -> dict:
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }
    if y_prob is not None and len(np.unique(y_true)) > 1:
        out["roc_auc"] = float(roc_auc_score(y_true, y_prob))
    else:
        out["roc_auc"] = float("nan")
    return out


def oof_fixed(X, y, model: str, cv) -> tuple[np.ndarray, np.ndarray, dict]:
    pred = np.zeros(len(y), dtype=int)
    prob = np.zeros(len(y), dtype=float)
    for tr, te in cv.split(X, y):
        # tiny inner val for C if fold large enough; else fixed C=1
        if len(tr) >= 12 and len(np.unique(y[tr])) > 1:
            sss = StratifiedShuffleSplit(
                n_splits=1, test_size=0.25, random_state=RANDOM_STATE
            )
            tr2, va = next(sss.split(np.zeros(len(tr)), y[tr]))
            tr_idx, va_idx = tr[tr2], tr[va]
            best_C, best_acc = 1.0, -1.0
            for C in C_GRID:
                pipe = make_pipe(model, C)
                pipe.fit(X[tr_idx], y[tr_idx])
                acc = accuracy_score(y[va_idx], pipe.predict(X[va_idx]))
                if acc > best_acc:
                    best_acc, best_C = acc, C
        else:
            best_C = 1.0
        pipe = make_pipe(model, best_C)
        pipe.fit(X[tr], y[tr])
        pred[te] = pipe.predict(X[te])
        if hasattr(pipe[-1], "predict_proba"):
            prob[te] = pipe.predict_proba(X[te])[:, 1]
        else:
            d = pipe.decision_function(X[te])
            # rank scores for AUC; logistic squash only for storage
            prob[te] = 1 / (1 + np.exp(-d))
    return pred, prob, metrics(y, pred, prob)


def oof_honest_pool(X_pool, y, model: str, cv, k: int = 15) -> tuple[np.ndarray, np.ndarray, dict, float]:
    pred = np.zeros(len(y), dtype=int)
    prob = np.zeros(len(y), dtype=float)
    selected_sets = []
    for tr, te in cv.split(X_pool, y):
        idx = select_topk_corr(X_pool[tr], y[tr], k=k, corr_max=0.70)
        selected_sets.append(set(idx))
        Xtr = X_pool[tr][:, idx]
        Xte = X_pool[te][:, idx]
        if len(tr) >= 12 and len(np.unique(y[tr])) > 1:
            sss = StratifiedShuffleSplit(
                n_splits=1, test_size=0.25, random_state=RANDOM_STATE
            )
            tr2, va = next(sss.split(np.zeros(len(tr)), y[tr]))
            best_C, best_acc = 1.0, -1.0
            for C in C_GRID:
                pipe = make_pipe(model, C)
                pipe.fit(Xtr[tr2], y[tr][tr2])
                acc = accuracy_score(y[tr][va], pipe.predict(Xtr[va]))
                if acc > best_acc:
                    best_acc, best_C = acc, C
        else:
            best_C = 1.0
        pipe = make_pipe(model, best_C)
        pipe.fit(Xtr, y[tr])
        pred[te] = pipe.predict(Xte)
        if hasattr(pipe[-1], "predict_proba"):
            prob[te] = pipe.predict_proba(Xte)[:, 1]
        else:
            d = pipe.decision_function(Xte)
            prob[te] = 1 / (1 + np.exp(-d))
    jacc = []
    for i in range(len(selected_sets)):
        for j in range(i + 1, len(selected_sets)):
            a, b = selected_sets[i], selected_sets[j]
            jacc.append(len(a & b) / max(1, len(a | b)))
    return pred, prob, metrics(y, pred, prob), float(np.mean(jacc) if jacc else 1.0)


def stratified_tvt_indices(y: np.ndarray, seed: int):
    n = len(y)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.20, random_state=seed)
    trainval_idx, test_idx = next(sss1.split(np.zeros(n), y))
    y_tv = y[trainval_idx]
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.25, random_state=seed + 17)
    tr_l, va_l = next(sss2.split(np.zeros(len(trainval_idx)), y_tv))
    return trainval_idx[tr_l], trainval_idx[va_l], test_idx


def tvt_fixed(X, y, model: str, n_splits: int = N_TVT) -> pd.DataFrame:
    rows = []
    for seed in range(n_splits):
        tr, va, te = stratified_tvt_indices(y, seed)
        best_C, best_acc = 1.0, -1.0
        for C in C_GRID:
            pipe = make_pipe(model, C)
            pipe.fit(X[tr], y[tr])
            acc = accuracy_score(y[va], pipe.predict(X[va]))
            if acc > best_acc:
                best_acc, best_C = acc, C
        pipe = make_pipe(model, best_C)
        pipe.fit(X[tr], y[tr])
        rows.append(
            {
                "seed": seed,
                "best_C": best_C,
                "train_acc": float(accuracy_score(y[tr], pipe.predict(X[tr]))),
                "val_acc": float(accuracy_score(y[va], pipe.predict(X[va]))),
                "test_acc": float(accuracy_score(y[te], pipe.predict(X[te]))),
                "test_f1": float(f1_score(y[te], pipe.predict(X[te]), zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def tvt_honest(X_pool, y, model: str, k: int = 15, n_splits: int = N_TVT) -> pd.DataFrame:
    rows = []
    for seed in range(n_splits):
        tr, va, te = stratified_tvt_indices(y, seed)
        idx = select_topk_corr(X_pool[tr], y[tr], k=k, corr_max=0.70)
        Xtr, Xva, Xte = X_pool[tr][:, idx], X_pool[va][:, idx], X_pool[te][:, idx]
        best_C, best_acc = 1.0, -1.0
        for C in C_GRID:
            pipe = make_pipe(model, C)
            pipe.fit(Xtr, y[tr])
            acc = accuracy_score(y[va], pipe.predict(Xva))
            if acc > best_acc:
                best_acc, best_C = acc, C
        pipe = make_pipe(model, best_C)
        pipe.fit(Xtr, y[tr])
        rows.append(
            {
                "seed": seed,
                "best_C": best_C,
                "n_feat": len(idx),
                "train_acc": float(accuracy_score(y[tr], pipe.predict(Xtr))),
                "val_acc": float(accuracy_score(y[va], pipe.predict(Xva))),
                "test_acc": float(accuracy_score(y[te], pipe.predict(Xte))),
                "test_f1": float(f1_score(y[te], pipe.predict(Xte), zero_division=0)),
            }
        )
    return pd.DataFrame(rows)


def permute_5fold(X, y, model: str, honest: bool = False, k: int = 15, n_perm: int = N_PERM):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    if honest:
        _, _, m, _ = oof_honest_pool(X, y, model, cv, k=k)
    else:
        _, _, m = oof_fixed(X, y, model, cv)
    observed = m["accuracy"]
    null = []
    rng = np.random.default_rng(0)
    for _ in range(n_perm):
        yp = y.copy()
        rng.shuffle(yp)
        if honest:
            _, _, mp, _ = oof_honest_pool(X, yp, model, cv, k=k)
        else:
            # fixed C for speed on null
            pred = np.zeros(len(yp), dtype=int)
            for tr, te in cv.split(X, yp):
                pipe = make_pipe(model, 1.0)
                pipe.fit(X[tr], yp[tr])
                pred[te] = pipe.predict(X[te])
            mp = {"accuracy": float(accuracy_score(yp, pred))}
        null.append(mp["accuracy"])
    null = np.asarray(null)
    p = (1 + np.sum(null >= observed)) / (1 + len(null))
    return {
        "observed_acc": float(observed),
        "null_mean": float(null.mean()),
        "null_std": float(null.std()),
        "pvalue": float(p),
    }


def dissimilar_group_oof(X, y, X_sim, model: str, honest: bool = False, k: int = 15):
    """Cluster episodes in X_sim space, then GroupKFold so train/test differ in style."""
    Xi = SimpleImputer(strategy="median").fit_transform(X_sim)
    Xs = StandardScaler().fit_transform(Xi)
    groups = KMeans(n_clusters=4, n_init=20, random_state=RANDOM_STATE).fit_predict(Xs)
    gkf = GroupKFold(n_splits=4)
    pred = np.zeros(len(y), dtype=int)
    for tr, te in gkf.split(X, y, groups):
        if honest:
            idx = select_topk_corr(X[tr], y[tr], k=k, corr_max=0.70)
            Xtr, Xte = X[tr][:, idx], X[te][:, idx]
        else:
            Xtr, Xte = X[tr], X[te]
        pipe = make_pipe(model, 1.0)
        pipe.fit(Xtr, y[tr])
        pred[te] = pipe.predict(Xte)
    return metrics(y, pred), groups


def summarize_tvt(df: pd.DataFrame) -> dict:
    return {
        "test_acc_mean": float(df["test_acc"].mean()),
        "test_acc_std": float(df["test_acc"].std()),
        "test_acc_q05": float(df["test_acc"].quantile(0.05)),
        "test_acc_q50": float(df["test_acc"].median()),
        "test_acc_q95": float(df["test_acc"].quantile(0.95)),
        "test_f1_mean": float(df["test_f1"].mean()),
        "train_acc_mean": float(df["train_acc"].mean()),
        "val_acc_mean": float(df["val_acc"].mean()),
        "gap_train_test": float((df["train_acc"] - df["test_acc"]).mean()),
    }


def load_feature_frame() -> pd.DataFrame:
    """Prefer augmented cache originals (includes prop_/cand_ physics terms)."""
    if CACHE.exists():
        raw = pd.read_csv(CACHE)
        df = raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
        return df
    return pd.read_csv(FEAT)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_feature_frame()
    pools = json.loads(POOLS.read_text(encoding="utf-8"))
    stable = json.loads(STABLE.read_text(encoding="utf-8"))["features"]

    fixed17 = [c for c in pools["pool17"] if c in df.columns]
    pool40 = [c for c in pools["pool40"] if c in df.columns]
    stable9 = [c for c in stable if c in df.columns]
    assert len(fixed17) == 17, (len(fixed17), [c for c in pools["pool17"] if c not in df.columns])
    assert len(pool40) == 40, (len(pool40), [c for c in pools["pool40"] if c not in df.columns])
    assert len(stable9) == 9, (len(stable9), [c for c in stable if c not in df.columns])

    y = df["label"].to_numpy(int)
    X17 = df[fixed17].to_numpy(float)
    X40 = df[pool40].to_numpy(float)
    X9 = df[stable9].to_numpy(float)

    print(f"N={len(y)}  fixed17={len(fixed17)} pool40={len(pool40)} stable9={len(stable9)}")
    print("label counts:", dict(zip(*np.unique(y, return_counts=True))))

    configs = [
        ("fixed17", X17, False),
        ("pool40_fixed", X40, False),
        ("pool40_honest15", X40, True),
        ("stable9", X9, False),
    ]

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    loo = LeaveOneOut()
    rows = []
    tvt_raw = []
    perm_rows = []
    dissim_rows = []

    for feat_name, X, honest in configs:
        for model in ("logreg", "svm_rbf"):
            print(f"\n=== {feat_name} / {model} ===")
            if honest:
                pred5, prob5, m5, jacc = oof_honest_pool(X, y, model, cv5, k=15)
                pred_loo, prob_loo, m_loo, _ = oof_honest_pool(X, y, model, loo, k=15)
                tvt = tvt_honest(X, y, model, k=15, n_splits=N_TVT)
                perm = permute_5fold(X, y, model, honest=True, k=15, n_perm=N_PERM)
                dis, _ = dissimilar_group_oof(X, y, X40, model, honest=True, k=15)
            else:
                pred5, prob5, m5 = oof_fixed(X, y, model, cv5)
                pred_loo, prob_loo, m_loo = oof_fixed(X, y, model, loo)
                jacc = 1.0
                tvt = tvt_fixed(X, y, model, n_splits=N_TVT)
                perm = permute_5fold(X, y, model, honest=False, n_perm=N_PERM)
                dis, _ = dissimilar_group_oof(X, y, X40, model, honest=False)

            st = summarize_tvt(tvt)
            print(
                f"  5fold acc={m5['accuracy']:.3f} f1={m5['f1']:.3f} | "
                f"LOO acc={m_loo['accuracy']:.3f} | "
                f"TVT test={st['test_acc_mean']:.3f}±{st['test_acc_std']:.3f} | "
                f"dissim={dis['accuracy']:.3f} | perm_p={perm['pvalue']:.4f}"
            )
            row = {
                "feature_set": feat_name,
                "model": model,
                "n_features": X.shape[1] if not honest else 15,
                "cv5_acc": m5["accuracy"],
                "cv5_f1": m5["f1"],
                "cv5_auc": m5["roc_auc"],
                "loo_acc": m_loo["accuracy"],
                "loo_f1": m_loo["f1"],
                "tvt_test_acc_mean": st["test_acc_mean"],
                "tvt_test_acc_std": st["test_acc_std"],
                "tvt_test_acc_q05": st["test_acc_q05"],
                "tvt_test_acc_q50": st["test_acc_q50"],
                "tvt_test_acc_q95": st["test_acc_q95"],
                "tvt_test_f1_mean": st["test_f1_mean"],
                "tvt_gap_train_test": st["gap_train_test"],
                "dissimilar_group_acc": dis["accuracy"],
                "dissimilar_group_f1": dis["f1"],
                "perm_pvalue": perm["pvalue"],
                "perm_null_mean": perm["null_mean"],
                "feature_jaccard": jacc,
            }
            rows.append(row)
            perm_rows.append({"feature_set": feat_name, "model": model, **perm})
            dissim_rows.append({"feature_set": feat_name, "model": model, **dis})
            t = tvt.copy()
            t["feature_set"] = feat_name
            t["model"] = model
            tvt_raw.append(t)

    res = pd.DataFrame(rows).sort_values(
        ["feature_set", "model"]
    )
    res.to_csv(OUT / "feature_set_comparison.csv", index=False)
    pd.concat(tvt_raw, ignore_index=True).to_csv(OUT / "tvt_raw.csv", index=False)
    pd.DataFrame(perm_rows).to_csv(OUT / "permutation_summary.csv", index=False)
    pd.DataFrame(dissim_rows).to_csv(OUT / "dissimilar_group_summary.csv", index=False)

    summary = {
        "n_episodes": int(len(y)),
        "label_counts": {str(k): int(v) for k, v in zip(*np.unique(y, return_counts=True))},
        "feature_sets": {
            "fixed17": fixed17,
            "pool40": pool40,
            "stable9": stable9,
        },
        "protocols": [
            "Stratified 5-fold OOF with inner val C tuning",
            "Leave-one-out OOF",
            "Repeated TVT 60/20/20 (n=40), C tuned on validation only",
            "Permutation null on 5-fold accuracy (n=200)",
            "Dissimilar GroupKFold (KMeans k=4 on standardized pool40)",
        ],
        "caveats": [
            "stable9 list was filtered using all 48 episodes (subset-stability) → mild soft leakage vs truly a priori features.",
            "fixed17/pool40 are curated physics pools; treating them as fixed avoids fold-wise selection leakage but not curator peeking.",
            "pool40_honest15 reselects features inside each train fold → fairest use of the pool40 candidate set.",
            "N=48 → TVT test std is large; report means with spreads, not a single split.",
        ],
        "results": res.to_dict(orient="records"),
    }
    (OUT / "feature_set_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Plot: TVT test acc distribution + protocol bars for logreg
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    order = ["fixed17", "pool40_fixed", "pool40_honest15", "stable9"]
    colors = {
        "fixed17": "#4C78A8",
        "pool40_fixed": "#F58518",
        "pool40_honest15": "#E45756",
        "stable9": "#54A24B",
    }
    raw = pd.concat(tvt_raw, ignore_index=True)
    for i, fs in enumerate(order):
        vals = raw[(raw.feature_set == fs) & (raw.model == "logreg")]["test_acc"]
        axes[0].boxplot(
            vals,
            positions=[i],
            widths=0.55,
            patch_artist=True,
            boxprops=dict(facecolor=colors[fs], alpha=0.7),
            medianprops=dict(color="black"),
        )
    axes[0].set_xticks(range(len(order)))
    axes[0].set_xticklabels(order, rotation=15)
    axes[0].set_ylabel("TVT test accuracy")
    axes[0].set_title("LogReg TVT test Acc (40 splits)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].axhline(0.5625, color="gray", ls="--", lw=1, label="majority≈0.56")
    axes[0].legend(fontsize=8)

    sub = res[res.model == "logreg"].set_index("feature_set").loc[order]
    x = np.arange(len(order))
    w = 0.22
    axes[1].bar(x - w, sub["cv5_acc"], w, label="5-fold", color="#4C78A8")
    axes[1].bar(x, sub["loo_acc"], w, label="LOO", color="#54A24B")
    axes[1].bar(x + w, sub["dissimilar_group_acc"], w, label="dissimilar group", color="#E45756")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(order, rotation=15)
    axes[1].set_ylim(0.4, 1.05)
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("LogReg protocol comparison")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "feature_set_comparison.png", dpi=150)
    plt.close(fig)

    # Markdown report
    lines = [
        "# Feature-set validation: fixed17 / pool40 / stable9",
        "",
        "Optimistic full-data top-|d| protocol은 제외. 피처셋마다 동일 검증 절차.",
        "",
        "## Feature sets",
        "",
        f"- **fixed17** ({len(fixed17)}): pre-specified physics-17, 전부 사용",
        f"- **pool40_fixed** ({len(pool40)}): physics-40 전부 사용",
        f"- **pool40_honest15**: pool40에서 fold마다 train-only top-15 (|d|, |r|<0.70 prune)",
        f"- **stable9** ({len(stable9)}): subset-stability min_freq≥0.6 고정 리스트 *(soft leakage caveat)*",
        "",
        "## Protocols",
        "",
        "1. Stratified 5-fold OOF (inner val로 C 선택)",
        "2. Leave-one-out OOF",
        "3. Repeated TVT 60/20/20 × 40 (C는 validation만)",
        "4. Permutation null (5-fold Acc, n=200)",
        "5. Dissimilar GroupKFold (pool40 공간 KMeans k=4)",
        "",
        "## Results table",
        "",
        res[
            [
                "feature_set",
                "model",
                "cv5_acc",
                "cv5_f1",
                "loo_acc",
                "tvt_test_acc_mean",
                "tvt_test_acc_std",
                "tvt_gap_train_test",
                "dissimilar_group_acc",
                "perm_pvalue",
                "feature_jaccard",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:.3f}"),
        "",
        "## Ranking (LogReg, by TVT test Acc mean)",
        "",
    ]
    rank = res[res.model == "logreg"].sort_values("tvt_test_acc_mean", ascending=False)
    for i, r in enumerate(rank.itertuples(), 1):
        lines.append(
            f"{i}. **{r.feature_set}**: TVT {r.tvt_test_acc_mean:.3f}±{r.tvt_test_acc_std:.3f}, "
            f"5-fold {r.cv5_acc:.3f}, LOO {r.loo_acc:.3f}, dissimilar {r.dissimilar_group_acc:.3f}, "
            f"perm p={r.perm_pvalue:.4f}"
        )
    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- Majority baseline ≈ 0.5625.",
            "- fixed17 / stable9는 피처가 고정이라 fold 선택 누수는 없음(단 stable9는 리스트 자체 soft leakage).",
            "- pool40_fixed는 차원이 커서 N=48에서 보통 fixed17/stable9보다 약하거나 비슷.",
            "- pool40_honest15는 풀을 후보로만 쓰고 train에서 고르므로, pool40의 공정 사용법에 가깝다.",
            "- Dissimilar group Acc가 크게 떨어지면 분포 이동(스타일 다른 episode)에 취약.",
            "",
            "## Artifacts",
            "",
            "- `feature_set_comparison.csv`",
            "- `tvt_raw.csv`",
            "- `permutation_summary.csv`",
            "- `dissimilar_group_summary.csv`",
            "- `feature_set_validation_summary.json`",
            "- `feature_set_comparison.png`",
        ]
    )
    (OUT / "feature_set_validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {OUT / 'feature_set_validation_report.md'}")


if __name__ == "__main__":
    main()
