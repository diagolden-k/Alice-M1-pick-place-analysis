#!/usr/bin/env python3
"""Leakage-free feature selection while sweeping held-out test size.

For each n_test:
  1) Stratified hold out n_test episodes (never used in selection).
  2) Run Strict-like shortlist on the remaining train pool.
  3) Fit LogReg on train pool; score held-out test.
  4) Aggregate Acc distributions + feature selection frequencies.
"""
from __future__ import annotations

import json
import re
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
ROOT = HERE.parents[2]
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
OUT = BUNDLE / "results" / "04_leakfree_ntest_sweep"
OUT.mkdir(parents=True, exist_ok=True)
# also mirror under ml/outputs for discoverability
OUT_MIRROR = ROOT / "ml" / "outputs" / "leakfree_ntest_sweep"
OUT_MIRROR.mkdir(parents=True, exist_ok=True)

STRICT5 = [
    "approach_track_err_std",
    "novel_finger_sync_at_grasplift_mean",
    "novel_lift_closure_slope",
    "novel_post_release_omega_max",
    "carry_right_vy_mean",
]
THEIR_TEST = {10, 15, 18, 26, 30, 34, 47, 48}

D_MIN = 0.55
Q_MAX = 0.10
CORR_THR = 0.70
STAB_MIN = 0.35
N_PERM = 350
N_BOOT = 20
BOOT_TOPK = 10
SHORTLIST_K = 5
N_SEEDS = 30
TEST_NS = [4, 6, 8, 10, 12, 16, 20]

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
    (
        "retreat_yank",
        re.compile(
            r"(prop_retreat_burst|retreat_(speed|joint_speed|vy)|cand_post_open|novel_post_release_(speed|omega))"
        ),
    ),
    (
        "regrasp_attempt",
        re.compile(
            r"(novel_has_regrasp|novel_n_approach_closure|novel_approach_closure|novel_approach_to_secure|novel_approach_frac|novel_n_peak|novel_n_closure_peak|novel_approach_partial)"
        ),
    ),
]


def physics_tag(name: str) -> tuple[bool, str]:
    if name in REJECT_EXACT:
        return False, "reject"
    for pat in REJECT_PATTERNS:
        if re.search(pat, name):
            return False, "reject"
    for mech, cre in MECH_RULES:
        if cre.search(name):
            return True, mech
    if re.match(r"^(approach|grasp|lift|carry|place|retreat|global)_", name):
        return False, "reject"
    if name.startswith(("cand_", "prop_", "novel_")):
        return False, "reject"
    return False, "reject"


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


def impute_1d(x: np.ndarray) -> np.ndarray:
    x = x.astype(float).copy()
    m = np.isfinite(x)
    fill = float(np.nanmedian(x[m])) if m.any() else 0.0
    x[~m] = fill
    return x


def bh_fdr(pvals: np.ndarray) -> np.ndarray:
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * n / (np.arange(1, n + 1))
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0, 1)
    out = np.empty(n, float)
    out[order] = q
    return out


def permute_d_pvalue(x, y, n_perm, rng) -> tuple[float, float]:
    x = impute_1d(x)
    obs = abs(cohens_d(x, y))
    if obs < 1e-12:
        return obs, 1.0
    ge = 0
    yw = y.copy()
    for _ in range(n_perm):
        rng.shuffle(yw)
        if abs(cohens_d(x, yw)) >= obs - 1e-15:
            ge += 1
    return obs, float((ge + 1) / (n_perm + 1))


def corr_matrix(X: np.ndarray) -> np.ndarray:
    Xc = X.astype(float).copy()
    for j in range(Xc.shape[1]):
        Xc[:, j] = impute_1d(Xc[:, j])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(Xc.T)
    return np.nan_to_num(c, nan=0.0)


def greedy_prune(score: np.ndarray, corr: np.ndarray, thr: float) -> list[int]:
    order = np.argsort(score)[::-1]
    kept: list[int] = []
    for j in order:
        if any(abs(corr[j, i]) >= thr for i in kept):
            continue
        kept.append(int(j))
    return kept


def make(C: float = 1.0) -> Pipeline:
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


def tune_C(X, y) -> float:
    counts = np.bincount(y)
    if counts.min() < 2 or len(y) < 6:
        return 1.0
    n_splits = max(2, min(4, int(counts.min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    best_C, best = 1.0, -1.0
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        accs = [
            accuracy_score(y[te], make(C).fit(X[tr], y[tr]).predict(X[te]))
            for tr, te in cv.split(X, y)
        ]
        m = float(np.mean(accs))
        if m > best:
            best, best_C = m, C
    return best_C


def coverage_ok(x: np.ndarray, n_req: int) -> bool:
    f = np.isfinite(x)
    return int(f.sum()) >= n_req and (float(np.nanstd(x[f])) > 1e-8 if f.any() else False)


def bootstrap_stab(X, y, cand_idx: list[int], n_boot: int, seed: int) -> np.ndarray:
    counts = np.zeros(X.shape[1])
    if len(y) < 8 or np.min(np.bincount(y)) < 2:
        return counts
    sss = StratifiedShuffleSplit(
        n_splits=n_boot, train_size=min(0.65, 1.0 - 2.0 / len(y)), random_state=seed
    )
    try:
        splits = list(sss.split(np.zeros(len(y)), y))
    except ValueError:
        return counts
    for tr, _ in splits:
        d = np.array([abs(cohens_d(X[tr, j], y[tr])) for j in cand_idx])
        el = np.where(d >= D_MIN)[0]
        if not len(el):
            continue
        cols = [cand_idx[i] for i in el]
        corr = corr_matrix(X[tr][:, cols])
        kept = greedy_prune(d[el], corr, CORR_THR)[:BOOT_TOPK]
        for li in kept:
            counts[cand_idx[el[li]]] += 1
    return counts / float(n_boot)


def select_shortlist(X, y, names, phys_ok, mech, rng, boot_seed: int) -> tuple[str, list[str]]:
    n = len(y)
    n_req = max(8, int(0.8 * n))
    g1 = np.array([coverage_ok(X[:, j], n_req) for j in range(X.shape[1])])
    abs_d = np.zeros(X.shape[1])
    raw_p = np.ones(X.shape[1])
    phys_g1 = np.where(g1 & phys_ok)[0]
    for j in phys_g1:
        d, p = permute_d_pvalue(X[:, j], y, N_PERM, rng)
        abs_d[j] = d
        raw_p[j] = p
    q_phys = np.ones(X.shape[1])
    if len(phys_g1):
        qs = bh_fdr(raw_p[phys_g1])
        for i, j in enumerate(phys_g1):
            q_phys[j] = qs[i]
    stab = bootstrap_stab(X, y, list(phys_g1), N_BOOT, boot_seed)

    rows = []
    for j, name in enumerate(names):
        g2 = bool(g1[j] and abs_d[j] >= D_MIN)
        g3 = bool(g2 and phys_ok[j] and q_phys[j] <= Q_MAX)
        g3r = bool(g2 and phys_ok[j] and raw_p[j] <= 0.01)
        g4 = bool(stab[j] >= STAB_MIN)
        rows.append(
            {
                "feature": name,
                "mechanism": mech[j],
                "abs_d": abs_d[j],
                "stab": stab[j],
                "pass_strict": bool(g1[j] and g2 and g3 and g4 and phys_ok[j]),
                "pass_strong": bool(
                    g1[j] and g2 and phys_ok[j] and (g3 or g3r) and stab[j] >= 0.25
                ),
            }
        )
    gate = pd.DataFrame(rows)
    surv = gate[gate.pass_strict].copy()
    tier = "STRICT"
    if surv.empty:
        surv = gate[gate.pass_strong].copy()
        tier = "STRONG"
    short: list[str] = []
    if surv.empty:
        return tier, short
    surv_names = surv.feature.tolist()
    idx = [names.index(n) for n in surv_names]
    corr = corr_matrix(X[:, idx])
    score = surv.stab.to_numpy() * 10 + surv.abs_d.to_numpy()
    kept = greedy_prune(score, corr, CORR_THR)
    cand = [surv_names[i] for i in kept]
    ordered = (
        gate[gate.feature.isin(cand)]
        .sort_values(["stab", "abs_d"], ascending=False)
        .feature.tolist()
    )
    mc: dict[str, int] = {}
    for f in ordered:
        m = gate.loc[gate.feature == f, "mechanism"].iloc[0]
        if mc.get(m, 0) >= 2:
            continue
        if f == "novel_finger_sync_mean" and any(
            x in short for x in ("novel_finger_sync_rms", "novel_finger_sync_at_grasplift_mean")
        ):
            continue
        if f == "novel_finger_sync_std" and any(
            x in short
            for x in (
                "novel_finger_sync_rms",
                "novel_finger_sync_mean",
                "novel_finger_sync_at_grasplift_mean",
            )
        ):
            continue
        if f == "novel_post_release_omega_mean" and "novel_post_release_omega_max" in short:
            continue
        if f == "carry_right_dy" and "carry_right_vy_mean" in short:
            continue
        short.append(f)
        mc[m] = mc.get(m, 0) + 1
        if len(short) >= SHORTLIST_K:
            break
    return tier, short


def eval_feats(X, y, feats, names, tr, te):
    if not feats:
        return None
    cols = [names.index(f) for f in feats]
    Xt, Xte = X[tr][:, cols], X[te][:, cols]
    yt, yte = y[tr], y[te]
    if len(np.unique(yt)) < 2 or len(yte) < 1:
        return None
    C = tune_C(Xt, yt)
    pred = make(C).fit(Xt, yt).predict(Xte)
    return {
        "acc": float(accuracy_score(yte, pred)),
        "bal": float(balanced_accuracy_score(yte, pred)),
        "f1": float(f1_score(yte, pred, zero_division=0)),
        "fail_recall": float(recall_score(yte, pred, pos_label=0, zero_division=0)),
        "majority": float(max(np.bincount(yte, minlength=2)) / len(yte)),
        "C": C,
        "n_feat": len(feats),
    }


def load_pool():
    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    meta = {"episode", "label", "aug_level", "parent_episode", "is_synthetic", "aug_id"}
    exist_cols = [c for c in existing.columns if c not in meta]
    novel_cols = [c for c in novel.columns if c.startswith("novel_")]
    df = existing[["episode", "label"] + exist_cols].merge(
        novel[["episode", "label"] + novel_cols], on=["episode", "label"], how="inner"
    )
    names = exist_cols + novel_cols
    X = df[names].to_numpy(float)
    y = df["label"].to_numpy(int)
    ids = df["episode"].to_numpy(int)
    phys_ok = np.array([physics_tag(n)[0] for n in names])
    mech = [physics_tag(n)[1] for n in names]
    return X, y, ids, names, phys_ok, mech


def summarize(vals: np.ndarray) -> dict:
    vals = np.asarray(vals, float)
    return {
        "mean": float(vals.mean()),
        "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
        "q05": float(np.quantile(vals, 0.05)),
        "q50": float(np.quantile(vals, 0.50)),
        "q95": float(np.quantile(vals, 0.95)),
        "min": float(vals.min()),
        "max": float(vals.max()),
        "n": int(len(vals)),
    }


def jaccard_mean(lists: list[list[str]]) -> float:
    js = []
    for i in range(len(lists)):
        for j in range(i + 1, len(lists)):
            a, b = set(lists[i]), set(lists[j])
            if not a and not b:
                continue
            js.append(len(a & b) / len(a | b))
    return float(np.mean(js)) if js else float("nan")


def main():
    X, y, ids, names, phys_ok, mech = load_pool()
    n = len(y)
    print(f"N={n} pool={len(names)} seeds={N_SEEDS} test_ns={TEST_NS}")

    raw_rows = []
    size_summary = []
    freq_rows = []

    for n_te in TEST_NS:
        print(f"\n=== n_test={n_te} ===")
        shortlists: list[list[str]] = []
        short_counts: Counter[str] = Counter()
        tiers: Counter[str] = Counter()
        accs, bals, fails = [], [], []
        strict5_cov = []

        for seed in range(N_SEEDS):
            sss = StratifiedShuffleSplit(n_splits=1, test_size=n_te / n, random_state=5000 + seed + n_te * 100)
            tr, te = next(sss.split(np.zeros(n), y))
            # enforce: selection only on tr
            rng = np.random.default_rng(7000 + seed + n_te * 17)
            tier, short = select_shortlist(X[tr], y[tr], names, phys_ok, mech, rng, 9000 + seed + n_te)
            tiers[tier] += 1
            shortlists.append(short)
            for f in short:
                short_counts[f] += 1
            strict5_cov.append(sum(1 for f in STRICT5 if f in short) / 5.0)

            m = eval_feats(X, y, short, names, tr, te)
            # also score frozen Strict5 / majority baselines for same split
            m_s5 = eval_feats(X, y, STRICT5, names, tr, te)
            row = {
                "n_test": n_te,
                "n_train": int(len(tr)),
                "seed": seed,
                "tier": tier,
                "features": ",".join(short),
                "n_feat": len(short),
                "strict5_coverage": strict5_cov[-1],
            }
            if m:
                row.update(
                    {
                        "acc": m["acc"],
                        "bal": m["bal"],
                        "f1": m["f1"],
                        "fail_recall": m["fail_recall"],
                        "majority": m["majority"],
                    }
                )
                accs.append(m["acc"])
                bals.append(m["bal"])
                fails.append(m["fail_recall"])
            if m_s5:
                row["acc_frozen_strict5"] = m_s5["acc"]
                row["bal_frozen_strict5"] = m_s5["bal"]
            raw_rows.append(row)

        if (seed + 1) % 10 == 0 or True:
            print(
                f"  done seeds={N_SEEDS} acc_mean={np.mean(accs):.3f} "
                f"jaccard={jaccard_mean(shortlists):.3f} "
                f"top={short_counts.most_common(3)}"
            )

        s_acc = summarize(np.array(accs))
        s_bal = summarize(np.array(bals))
        s_fail = summarize(np.array(fails))
        frozen_acc = [r["acc_frozen_strict5"] for r in raw_rows if r["n_test"] == n_te and "acc_frozen_strict5" in r]
        size_summary.append(
            {
                "n_test": n_te,
                "n_train": n - n_te,
                "n_seeds": N_SEEDS,
                "acc_mean": s_acc["mean"],
                "acc_std": s_acc["std"],
                "acc_q05": s_acc["q05"],
                "acc_q50": s_acc["q50"],
                "acc_q95": s_acc["q95"],
                "acc_min": s_acc["min"],
                "acc_max": s_acc["max"],
                "bal_mean": s_bal["mean"],
                "fail_recall_mean": s_fail["mean"],
                "fail_recall_q05": s_fail["q05"],
                "mean_shortlist_jaccard": jaccard_mean(shortlists),
                "mean_strict5_coverage": float(np.mean(strict5_cov)),
                "tier_strict": tiers.get("STRICT", 0),
                "tier_strong": tiers.get("STRONG", 0),
                "frozen_strict5_acc_mean": float(np.mean(frozen_acc)) if frozen_acc else None,
                "frozen_strict5_acc_q05": float(np.quantile(frozen_acc, 0.05)) if frozen_acc else None,
                "top_features": ";".join(f"{f}:{c/N_SEEDS:.2f}" for f, c in short_counts.most_common(8)),
            }
        )
        for f, c in short_counts.most_common():
            freq_rows.append(
                {
                    "n_test": n_te,
                    "feature": f,
                    "shortlist_freq": c / float(N_SEEDS),
                    "shortlist_count": c,
                    "in_orig_strict5": f in STRICT5,
                }
            )

    # Special: fixed teammate Test8 once (select on remaining 40)
    print("\n=== fixed their Test8 ===")
    te = np.array([i for i, e in enumerate(ids) if e in THEIR_TEST])
    tr = np.array([i for i in range(n) if i not in set(te)])
    rng = np.random.default_rng(42)
    tier, short = select_shortlist(X[tr], y[tr], names, phys_ok, mech, rng, 42)
    m = eval_feats(X, y, short, names, tr, te)
    m_s5 = eval_feats(X, y, STRICT5, names, tr, te)
    fixed = {
        "protocol": "their_fixed_test8",
        "n_test": 8,
        "tier": tier,
        "shortlist": short,
        "acc_leakfree_select": None if not m else m["acc"],
        "bal_leakfree_select": None if not m else m["bal"],
        "fail_recall_leakfree_select": None if not m else m["fail_recall"],
        "acc_frozen_strict5": None if not m_s5 else m_s5["acc"],
    }
    print(" fixed", fixed)

    raw_df = pd.DataFrame(raw_rows)
    sum_df = pd.DataFrame(size_summary)
    freq_df = pd.DataFrame(freq_rows)
    raw_df.to_csv(OUT / "sweep_raw.csv", index=False)
    sum_df.to_csv(OUT / "sweep_summary.csv", index=False)
    freq_df.to_csv(OUT / "feature_frequency_by_ntest.csv", index=False)
    for p in (OUT_MIRROR,):
        raw_df.to_csv(p / "sweep_raw.csv", index=False)
        sum_df.to_csv(p / "sweep_summary.csv", index=False)
        freq_df.to_csv(p / "feature_frequency_by_ntest.csv", index=False)

    # pivot top features across n_test for Strict5 + frequent others
    focus = list(STRICT5) + [
        f
        for f in freq_df.groupby("feature")["shortlist_freq"].max().sort_values(ascending=False).index
        if f not in STRICT5
    ][:8]
    pivot_rows = []
    for f in focus:
        row = {"feature": f, "in_orig_strict5": f in STRICT5}
        for n_te in TEST_NS:
            sub = freq_df[(freq_df.feature == f) & (freq_df.n_test == n_te)]
            row[f"freq_n{n_te}"] = float(sub.shortlist_freq.iloc[0]) if len(sub) else 0.0
        pivot_rows.append(row)
    pivot = pd.DataFrame(pivot_rows)
    pivot.to_csv(OUT / "strict5_freq_pivot.csv", index=False)
    pivot.to_csv(OUT_MIRROR / "strict5_freq_pivot.csv", index=False)

    payload = {
        "protocol": "leakage_free_select_then_score_heldout_ntest_sweep",
        "n_seeds": N_SEEDS,
        "test_ns": TEST_NS,
        "gates": {
            "D_MIN": D_MIN,
            "Q_MAX": Q_MAX,
            "STAB_MIN": STAB_MIN,
            "N_PERM": N_PERM,
            "N_BOOT": N_BOOT,
        },
        "size_summary": size_summary,
        "fixed_test8": fixed,
        "note": "Features selected only on train fold; held-out test never enters gates. Frozen Strict5 Acc is a soft-leaky baseline on the same splits.",
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_MIRROR / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== SUMMARY ===")
    print(sum_df[["n_test", "acc_mean", "acc_q05", "acc_q50", "mean_shortlist_jaccard", "mean_strict5_coverage", "frozen_strict5_acc_mean"]].to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
