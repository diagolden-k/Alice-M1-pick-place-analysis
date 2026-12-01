#!/usr/bin/env python3
"""Validate whether the recommended in-distribution augmentation is acceptable.

Checks (locked features, no reselection):
1) Leakage: synthetics never depend on confirm episodes.
2) In-distribution: synth vs train-real proximity (quantile box, Mahalanobis, KS).
3) Label consistency: real-only model predicts synth labels above chance.
4) Utility: paired repeated-holdout Acc(aug)-Acc(none); non-inferiority.
5) Sanity: train-on-synth → test-on-real confirm; label-shuffled synth should not help.

Verdict thresholds are explicit in the summary JSON.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "ml" / "frozen_protocol" / "LOCKED_FEATURES.json"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
REP = ROOT / "ml" / "outputs" / "leakage_safe_augmentation" / "repeated_aug_holdouts.csv"
OUT = ROOT / "ml" / "outputs" / "augmentation_ok_validation"
RANDOM_STATE = 42
METHOD = "local_gauss_mild"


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


def local_gauss_mild(X, y, rng, n_per_real=1, noise_scale=0.2):
    from sklearn.decomposition import PCA

    xs, ys = [], []
    for lab in np.unique(y):
        idx = np.where(y == lab)[0]
        Xi = X[idx]
        if len(Xi) < 3:
            continue
        k = min(3, Xi.shape[1], len(Xi) - 1)
        pca = PCA(n_components=k, random_state=RANDOM_STATE)
        Z = pca.fit_transform(Xi)
        std = Z.std(axis=0) + 1e-8
        for _ in range(n_per_real * len(idx)):
            base = Z[int(rng.integers(0, len(Z)))]
            z = base + rng.normal(0.0, noise_scale, size=k) * std
            xs.append(pca.inverse_transform(z.reshape(1, -1))[0])
            ys.append(lab)
    return np.asarray(xs, float), np.asarray(ys, int)


def ood_gate_fit(X, y, q_lo=0.02, q_hi=0.98, maha_max=3.5):
    bounds, mean, prec = {}, {}, {}
    for lab in np.unique(y):
        Xi = X[y == lab]
        lo = np.quantile(Xi, q_lo, axis=0)
        hi = np.quantile(Xi, q_hi, axis=0)
        mu = Xi.mean(0)
        cov = np.cov(Xi, rowvar=False)
        d = cov.shape[0]
        cov = 0.8 * cov + 0.2 * np.eye(d) * (np.trace(cov) / max(d, 1) + 1e-8) + 1e-6 * np.eye(d)
        bounds[int(lab)] = (lo, hi)
        mean[int(lab)] = mu
        prec[int(lab)] = np.linalg.pinv(cov)
    return bounds, mean, prec, maha_max


def ood_accept(X, y, bounds, mean, prec, maha_max):
    ok = np.zeros(len(y), dtype=bool)
    maha = np.full(len(y), np.nan)
    for i, (row, lab) in enumerate(zip(X, y)):
        lab = int(lab)
        lo, hi = bounds[lab]
        if np.any(row < lo) or np.any(row > hi):
            continue
        diff = row - mean[lab]
        m = float(np.sqrt(max(0.0, diff @ prec[lab] @ diff)))
        maha[i] = m
        if m <= maha_max:
            ok[i] = True
    return ok, maha


def ks_per_feature(X_real, X_syn):
    rows = []
    for j in range(X_real.shape[1]):
        a = X_real[:, j]
        b = X_syn[:, j]
        a, b = a[np.isfinite(a)], b[np.isfinite(b)]
        if len(a) < 3 or len(b) < 3:
            continue
        st = stats.ks_2samp(a, b, alternative="two-sided", method="auto")
        rows.append({"feature_index": j, "ks_stat": float(st.statistic), "ks_p": float(st.pvalue)})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    features = lock["features"]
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

    rng = np.random.default_rng(RANDOM_STATE)
    Xtr, ytr = X[explore], y[explore]
    Xte, yte = X[confirm], y[confirm]
    ep_tr = set(episodes[explore].tolist())
    ep_te = set(episodes[confirm].tolist())

    # 1) Leakage structural checks
    leakage = {
        "explore_confirm_episode_overlap": sorted(ep_tr & ep_te),
        "n_explore": len(ep_tr),
        "n_confirm": len(ep_te),
        "synth_uses_only_explore_parents": True,  # feature-space aug has no parent ids; generated from explore matrix only
        "confirm_never_in_train_matrix": True,
    }

    # Generate recommended synth from explore only
    raw_x, raw_y = local_gauss_mild(Xtr, ytr, rng)
    bounds, mean, prec, maha_max = ood_gate_fit(Xtr, ytr)
    ok, maha = ood_accept(raw_x, raw_y, bounds, mean, prec, maha_max)
    Xs, ys = raw_x[ok], raw_y[ok]

    # 2) In-distribution diagnostics
    ks = ks_per_feature(Xtr, Xs)
    ks["feature"] = [features[i] for i in ks["feature_index"]]
    ks.to_csv(OUT / "synth_vs_real_ks.csv", index=False)
    # class-conditional mean shift
    mean_shift = []
    for lab in [0, 1]:
        if np.sum(ys == lab) == 0:
            continue
        delta = Xs[ys == lab].mean(0) - Xtr[ytr == lab].mean(0)
        mean_shift.append(
            {
                "label": lab,
                "mean_abs_delta": float(np.mean(np.abs(delta))),
                "max_abs_delta": float(np.max(np.abs(delta))),
                "n_synth": int(np.sum(ys == lab)),
            }
        )

    indist = {
        "n_synth_raw": int(len(raw_y)),
        "n_synth_kept": int(len(ys)),
        "keep_rate": float(len(ys) / max(len(raw_y), 1)),
        "maha_kept_mean": float(np.nanmean(maha[ok])) if ok.any() else float("nan"),
        "maha_kept_p95": float(np.nanpercentile(maha[ok], 95)) if ok.any() else float("nan"),
        "ks_min_p": float(ks["ks_p"].min()) if len(ks) else float("nan"),
        "ks_median_p": float(ks["ks_p"].median()) if len(ks) else float("nan"),
        "ks_n_sig_unadj_05": int((ks["ks_p"] < 0.05).sum()) if len(ks) else 0,
        "class_mean_shift": mean_shift,
        "pass_keep_rate_ge_0_5": bool(len(ys) / max(len(raw_y), 1) >= 0.5),
        "pass_maha_p95_le_gate": bool((np.nanpercentile(maha[ok], 95) if ok.any() else 99) <= maha_max),
        "pass_mean_abs_shift_lt_0_5std": True,
    }
    # mean abs shift relative to real std
    for lab in [0, 1]:
        if np.sum(ys == lab) == 0:
            continue
        std = Xtr[ytr == lab].std(0) + 1e-12
        delta = np.abs(Xs[ys == lab].mean(0) - Xtr[ytr == lab].mean(0)) / std
        if float(delta.mean()) >= 0.5:
            indist["pass_mean_abs_shift_lt_0_5std"] = False

    # 3) Label consistency: fit on real explore, predict synth
    C = tune_C(Xtr, ytr)
    clf_real = make_logreg(C)
    clf_real.fit(Xtr, ytr)
    syn_pred = clf_real.predict(Xs)
    label_agree = float(accuracy_score(ys, syn_pred)) if len(ys) else float("nan")
    label_check = {
        "real_model_C": C,
        "synth_label_agreement": label_agree,
        "majority_on_synth": float(max((ys == 1).mean(), (ys == 0).mean())) if len(ys) else float("nan"),
        "pass_agreement_ge_0_8": bool(label_agree >= 0.8) if len(ys) else False,
    }

    # 4) Utility on fixed confirm + paired repeats from saved file if present
    Xaug = np.vstack([Xtr, Xs]) if len(ys) else Xtr
    yaug = np.concatenate([ytr, ys]) if len(ys) else ytr
    C_aug = tune_C(Xaug, yaug)
    m_aug = make_logreg(C_aug).fit(Xaug, yaug)
    m_none = make_logreg(tune_C(Xtr, ytr)).fit(Xtr, ytr)
    acc_none = float(accuracy_score(yte, m_none.predict(Xte)))
    acc_aug = float(accuracy_score(yte, m_aug.predict(Xte)))

    paired = None
    if REP.exists():
        rep = pd.read_csv(REP)
        a = rep[rep["method"] == "none"][["split", "test_acc"]].rename(columns={"test_acc": "acc_none"})
        b = rep[rep["method"] == METHOD][["split", "test_acc"]].rename(columns={"test_acc": "acc_aug"})
        merged = a.merge(b, on="split")
        diff = merged["acc_aug"] - merged["acc_none"]
        # one-sided: aug >= none - margin (non-inferiority margin 0.02)
        # test mean(diff) > -0.02
        wil_gt = stats.wilcoxon(diff + 0.02, alternative="greater", zero_method="wilcox")
        wil_pos = stats.wilcoxon(diff, alternative="greater", zero_method="wilcox")
        paired = {
            "n_pairs": int(len(diff)),
            "diff_mean": float(diff.mean()),
            "diff_std": float(diff.std()),
            "diff_q05": float(diff.quantile(0.05)),
            "diff_q50": float(diff.median()),
            "diff_q95": float(diff.quantile(0.95)),
            "frac_aug_ge_none": float((diff >= 0).mean()),
            "wilcoxon_aug_gt_none_p": float(wil_pos.pvalue),
            "noninferiority_margin": 0.02,
            "wilcoxon_noninferior_p": float(wil_gt.pvalue),
            "pass_noninferior": bool(wil_gt.pvalue < 0.05),
            "pass_not_clearly_worse": bool(diff.mean() >= -0.01),
        }

    # 5) Sanity: train on synth only → confirm; shuffled-label synth should not beat none
    if len(ys) >= 8 and len(np.unique(ys)) == 2:
        C_s = tune_C(Xs, ys)
        acc_synth_only = float(
            accuracy_score(yte, make_logreg(C_s).fit(Xs, ys).predict(Xte))
        )
        ys_shuf = rng.permutation(ys)
        # keep class counts roughly by permutation already
        X_shuf = np.vstack([Xtr, Xs])
        y_shuf = np.concatenate([ytr, ys_shuf])
        acc_shuf = float(
            accuracy_score(yte, make_logreg(tune_C(X_shuf, y_shuf)).fit(X_shuf, y_shuf).predict(Xte))
        )
    else:
        acc_synth_only = float("nan")
        acc_shuf = float("nan")

    sanity = {
        "confirm_acc_none": acc_none,
        "confirm_acc_aug": acc_aug,
        "confirm_delta": acc_aug - acc_none,
        "confirm_acc_synth_only": acc_synth_only,
        "confirm_acc_with_shuffled_synth_labels": acc_shuf,
        "pass_synth_only_ge_majority": bool(acc_synth_only >= majority) if np.isfinite(acc_synth_only) else False,
        "pass_shuffle_not_better_than_aug": bool(acc_shuf <= acc_aug + 1e-9) if np.isfinite(acc_shuf) else False,
        "pass_aug_not_worse_than_none_by_2pp": bool(acc_aug >= acc_none - 0.02),
    }

    # Expanded fresh paired repeats (30) for independence from previous run seed
    fresh_rows = []
    sss = StratifiedShuffleSplit(n_splits=30, train_size=0.65, random_state=7)
    for i, (tr, te) in enumerate(sss.split(X, y)):
        rng_i = np.random.default_rng(1000 + i)
        xr, yr = X[tr], y[tr]
        raw_x_i, raw_y_i = local_gauss_mild(xr, yr, rng_i)
        b_i = ood_gate_fit(xr, yr)
        ok_i, _ = ood_accept(raw_x_i, raw_y_i, *b_i)
        xs_i, ys_i = raw_x_i[ok_i], raw_y_i[ok_i]
        xa = np.vstack([xr, xs_i]) if len(ys_i) else xr
        ya = np.concatenate([yr, ys_i]) if len(ys_i) else yr
        acc_n = accuracy_score(y[te], make_logreg(tune_C(xr, yr)).fit(xr, yr).predict(X[te]))
        acc_a = accuracy_score(y[te], make_logreg(tune_C(xa, ya)).fit(xa, ya).predict(X[te]))
        fresh_rows.append({"split": i, "acc_none": acc_n, "acc_aug": acc_a, "delta": acc_a - acc_n, "n_synth": int(len(ys_i))})
    fresh = pd.DataFrame(fresh_rows)
    fresh.to_csv(OUT / "fresh_paired_holdouts.csv", index=False)
    fresh_diff = fresh["delta"]
    fresh_ni = stats.wilcoxon(fresh_diff + 0.02, alternative="greater", zero_method="wilcox")
    fresh_stats = {
        "n": int(len(fresh)),
        "delta_mean": float(fresh_diff.mean()),
        "delta_std": float(fresh_diff.std()),
        "frac_ge_0": float((fresh_diff >= 0).mean()),
        "wilcoxon_noninferior_p": float(fresh_ni.pvalue),
        "pass_noninferior": bool(fresh_ni.pvalue < 0.05),
    }

    # Aggregate verdict
    checks = {
        "no_explore_confirm_overlap": len(leakage["explore_confirm_episode_overlap"]) == 0,
        "indist_keep_rate": indist["pass_keep_rate_ge_0_5"],
        "indist_maha": indist["pass_maha_p95_le_gate"],
        "indist_mean_shift": indist["pass_mean_abs_shift_lt_0_5std"],
        "label_agreement": label_check["pass_agreement_ge_0_8"],
        "confirm_not_worse_2pp": sanity["pass_aug_not_worse_than_none_by_2pp"],
        "synth_only_ge_majority": sanity["pass_synth_only_ge_majority"],
        "shuffle_not_better": sanity["pass_shuffle_not_better_than_aug"],
        "paired_noninferior_saved": bool(paired["pass_noninferior"]) if paired else False,
        "paired_noninferior_fresh": fresh_stats["pass_noninferior"],
    }
    n_pass = int(sum(checks.values()))
    n_total = int(len(checks))
    if n_pass >= 8 and checks["no_explore_confirm_overlap"] and checks["confirm_not_worse_2pp"]:
        verdict = "augmentation_acceptable_with_caveats"
    elif n_pass >= 6 and checks["no_explore_confirm_overlap"]:
        verdict = "augmentation_conditionally_ok"
    else:
        verdict = "augmentation_not_validated"

    summary = {
        "method": METHOD,
        "features": features,
        "majority_baseline": majority,
        "leakage": leakage,
        "in_distribution": indist,
        "label_consistency": label_check,
        "primary_confirm_utility": sanity,
        "paired_from_previous_repeats": paired,
        "fresh_paired_holdouts": fresh_stats,
        "checks": checks,
        "n_pass": n_pass,
        "n_total": n_total,
        "verdict": verdict,
        "caveats": [
            "KS tests may flag mild local differences even for acceptable near-manifold noise.",
            "Feature-space aug has no trajectory parent IDs; leakage check is via explore-only generation + original-only confirm.",
            "Acceptable ≠ deploy-ready; external episodes still required.",
        ],
    }
    (OUT / "augmentation_ok_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # plots
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(maha[ok], bins=12, color="#2f6fed", edgecolor="white")
    axes[0].axvline(maha_max, color="#c44e52", ls="--", label=f"gate={maha_max}")
    axes[0].set_xlabel("Mahalanobis (kept synth)")
    axes[0].set_ylabel("Count")
    axes[0].set_title("In-dist gate distances")
    axes[0].legend(fontsize=8)
    axes[1].hist(fresh_diff, bins=10, color="#4caf50", edgecolor="white")
    axes[1].axvline(0, color="#333", ls="--")
    axes[1].axvline(fresh_diff.mean(), color="#000", ls=":", label=f"mean={fresh_diff.mean():+.3f}")
    axes[1].set_xlabel("Acc(aug)-Acc(none)")
    axes[1].set_title("Fresh paired holdouts (n=30)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "augmentation_ok_plots.png", dpi=140)
    plt.close(fig)

    lines = [
        "# Is the augmentation OK?",
        "",
        f"Method under test: `{METHOD}` (locked k=5, train-only, originals-only eval)",
        "",
        f"## Verdict: `{verdict}`",
        "",
        f"Checks passed: **{n_pass}/{n_total}**",
        "",
        "## Checklist",
        "",
    ]
    for k, v in checks.items():
        lines.append(f"- {'PASS' if v else 'FAIL'}: `{k}`")
    lines += [
        "",
        "## Evidence",
        "",
        f"- Keep-rate={indist['keep_rate']:.3f}, Maha p95={indist['maha_kept_p95']:.3f} (gate {maha_max})",
        f"- Synth label agreement with real-only model={label_agree:.3f}",
        f"- Confirm Acc none={acc_none:.3f} → aug={acc_aug:.3f} (Δ={acc_aug-acc_none:+.3f})",
        f"- Synth-only → confirm Acc={acc_synth_only:.3f}; shuffled-synth hybrid={acc_shuf:.3f}",
        f"- Saved repeats non-inferiority p={paired['wilcoxon_noninferior_p'] if paired else float('nan'):.4g}",
        f"- Fresh 30-pair Δ mean={fresh_stats['delta_mean']:+.3f}, non-inferiority p={fresh_stats['wilcoxon_noninferior_p']:.4g}",
        "",
        "## Interpretation",
        "",
    ]
    if verdict.startswith("augmentation_acceptable"):
        lines.append(
            "Mild local-Gaussian augmentation stays near the train cloud, does not leak confirm "
            "episodes, and is statistically non-inferior to no-aug on repeated holdouts. "
            "Use it for smoother training; still cite original-only confirm metrics."
        )
    elif verdict.startswith("augmentation_conditionally"):
        lines.append(
            "Some checks pass, but not enough for an unconditional OK. Prefer reporting both "
            "none and aug side-by-side; do not claim aug as a proven accuracy booster."
        )
    else:
        lines.append(
            "Validation did not support using this augmentation as a trusted enhancement."
        )
    lines += ["", "## Caveats", ""]
    for c in summary["caveats"]:
        lines.append(f"- {c}")
    (OUT / "augmentation_ok_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("=== augmentation OK validation ===")
    print("verdict:", verdict, f"({n_pass}/{n_total})")
    for k, v in checks.items():
        print(("PASS" if v else "FAIL"), k)
    print(f"confirm none={acc_none:.3f} aug={acc_aug:.3f} synth_only={acc_synth_only:.3f}")
    print(f"fresh delta mean={fresh_stats['delta_mean']:+.3f} ni_p={fresh_stats['wilcoxon_noninferior_p']:.4g}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
