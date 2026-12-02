#!/usr/bin/env python3
"""Leakage-free selection while sweeping feature count k.

Protocol (per seed):
  1) Stratified hold-out n_test episodes (never used in selection).
  2) Run Strict-like gates on train; rank survivors (stab, |d|) + corr prune.
  3) Score held-out test with top-k for k in K_GRID.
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
OUT = BUNDLE / "results" / "05_leakfree_k_sweep"
OUT.mkdir(parents=True, exist_ok=True)
OUT_MIRROR = ROOT / "ml" / "outputs" / "leakfree_k_sweep"
OUT_MIRROR.mkdir(parents=True, exist_ok=True)

STRICT5 = [
    "approach_track_err_std",
    "novel_finger_sync_at_grasplift_mean",
    "novel_lift_closure_slope",
    "novel_post_release_omega_max",
    "carry_right_vy_mean",
]
LOCKED5 = [
    "approach_track_err_std",
    "approach_speed_maxabs",
    "lift_closure_std",
    "carry_right_vy_mean",
    "prop_retreat_burst_speed",
]

D_MIN = 0.55
Q_MAX = 0.10
CORR_THR = 0.70
STAB_MIN = 0.35
N_PERM = 350
N_BOOT = 20
BOOT_TOPK = 12
N_SEEDS = 30
N_TEST = 8  # primary holdout size (matches prior leak-free Test8 work)
K_GRID = [1, 2, 3, 5, 8, 10, 12]
# also repeat a lighter sweep at n_test=12 for sensitivity
N_TEST_ALT = 12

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


def cohens_d(x, y) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    x1, x0 = x1[np.isfinite(x1)], x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return 0.0
    sp = np.sqrt(
        ((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1))
        / (len(x1) + len(x0) - 2)
    )
    return 0.0 if sp < 1e-12 else float((x1.mean() - x0.mean()) / sp)


def impute_1d(x):
    x = x.astype(float).copy()
    m = np.isfinite(x)
    fill = float(np.nanmedian(x[m])) if m.any() else 0.0
    x[~m] = fill
    return x


def bh_fdr(pvals):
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


def permute_d_pvalue(x, y, n_perm, rng):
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


def corr_matrix(X):
    Xc = X.astype(float).copy()
    for j in range(Xc.shape[1]):
        Xc[:, j] = impute_1d(Xc[:, j])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(Xc.T)
    return np.nan_to_num(c, nan=0.0)


def greedy_prune(score, corr, thr):
    order = np.argsort(score)[::-1]
    kept = []
    for j in order:
        if any(abs(corr[j, i]) >= thr for i in kept):
            continue
        kept.append(int(j))
    return kept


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
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        accs = [
            accuracy_score(y[te], make(C).fit(X[tr], y[tr]).predict(X[te]))
            for tr, te in cv.split(X, y)
        ]
        m = float(np.mean(accs))
        if m > best:
            best, best_C = m, C
    return best_C


def coverage_ok(x, n_req):
    f = np.isfinite(x)
    return int(f.sum()) >= n_req and (float(np.nanstd(x[f])) > 1e-8 if f.any() else False)


def bootstrap_stab(X, y, cand_idx, n_boot, seed):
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


def clone_blocked(f, short):
    if f == "novel_finger_sync_mean" and any(
        x in short for x in ("novel_finger_sync_rms", "novel_finger_sync_at_grasplift_mean")
    ):
        return True
    if f == "novel_finger_sync_std" and any(
        x in short
        for x in (
            "novel_finger_sync_rms",
            "novel_finger_sync_mean",
            "novel_finger_sync_at_grasplift_mean",
        )
    ):
        return True
    if f == "novel_post_release_omega_mean" and "novel_post_release_omega_max" in short:
        return True
    if f == "carry_right_dy" and "carry_right_vy_mean" in short:
        return True
    return False


def select_ranked(X, y, names, phys_ok, mech, rng, boot_seed, mech_cap: int | None):
    """Return (tier, ranked feature list after gates + corr prune [+ optional mech cap])."""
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
                "abs_d": float(abs_d[j]),
                "stab": float(stab[j]),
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
    if surv.empty:
        return tier, [], gate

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

    ranked: list[str] = []
    mc: dict[str, int] = {}
    for f in ordered:
        if clone_blocked(f, ranked):
            continue
        m = gate.loc[gate.feature == f, "mechanism"].iloc[0]
        if mech_cap is not None and mc.get(m, 0) >= mech_cap:
            continue
        ranked.append(f)
        mc[m] = mc.get(m, 0) + 1
    return tier, ranked, gate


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
        "n_feat_used": len(feats),
    }


def summarize(vals):
    vals = np.asarray(vals, float)
    if len(vals) == 0:
        return None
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


def jaccard_mean(lists):
    js = []
    for i in range(len(lists)):
        for j in range(i + 1, len(lists)):
            a, b = set(lists[i]), set(lists[j])
            if not a and not b:
                continue
            js.append(len(a & b) / max(1, len(a | b)))
    return float(np.mean(js)) if js else float("nan")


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
    phys_ok = np.array([physics_tag(n)[0] for n in names])
    mech = [physics_tag(n)[1] for n in names]
    return X, y, names, phys_ok, mech


def run_setting(X, y, names, phys_ok, mech, n_test: int, mech_cap: int | None, tag: str):
    n = len(y)
    raw = []
    ranked_by_seed = []
    print(f"\n=== {tag} n_test={n_test} mech_cap={mech_cap} ===")
    for seed in range(N_SEEDS):
        sss = StratifiedShuffleSplit(
            n_splits=1, test_size=n_test / n, random_state=12000 + seed + n_test * 97
        )
        tr, te = next(sss.split(np.zeros(n), y))
        rng = np.random.default_rng(15000 + seed + n_test * 13 + (0 if mech_cap is None else mech_cap))
        tier, ranked, _ = select_ranked(
            X[tr], y[tr], names, phys_ok, mech, rng, 18000 + seed + n_test, mech_cap
        )
        ranked_by_seed.append(ranked)
        # baselines on same split
        m_s5 = eval_feats(X, y, STRICT5, names, tr, te)
        m_l5 = eval_feats(X, y, LOCKED5, names, tr, te)
        for k in K_GRID:
            feats = ranked[:k]
            m = eval_feats(X, y, feats, names, tr, te)
            row = {
                "setting": tag,
                "n_test": n_test,
                "mech_cap": mech_cap if mech_cap is not None else -1,
                "seed": seed,
                "tier": tier,
                "k_target": k,
                "k_actual": len(feats),
                "ranked_len": len(ranked),
                "features": ",".join(feats),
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
            if m_s5:
                row["acc_frozen_strict5"] = m_s5["acc"]
            if m_l5:
                row["acc_frozen_locked5"] = m_l5["acc"]
            raw.append(row)
        if (seed + 1) % 10 == 0:
            print(f"  seed {seed+1}/{N_SEEDS} ranked_len={len(ranked)} tier={tier}")

    raw_df = pd.DataFrame(raw)
    # summary per k
    summaries = []
    for k in K_GRID:
        sub = raw_df[raw_df.k_target == k]
        acc = sub["acc"].dropna().to_numpy(float)
        bal = sub["bal"].dropna().to_numpy(float) if "bal" in sub else np.array([])
        fr = sub["fail_recall"].dropna().to_numpy(float) if "fail_recall" in sub else np.array([])
        tops = [r.split(",")[:k] if r else [] for r in sub["features"].fillna("")]
        # feature freq among seeds for this k
        cnt = Counter()
        for feats in tops:
            for f in feats:
                if f:
                    cnt[f] += 1
        s_acc = summarize(acc)
        summaries.append(
            {
                "setting": tag,
                "n_test": n_test,
                "mech_cap": mech_cap if mech_cap is not None else -1,
                "k": k,
                "acc_mean": s_acc["mean"],
                "acc_std": s_acc["std"],
                "acc_q05": s_acc["q05"],
                "acc_q50": s_acc["q50"],
                "acc_min": s_acc["min"],
                "acc_max": s_acc["max"],
                "bal_mean": float(np.mean(bal)) if len(bal) else None,
                "fail_recall_mean": float(np.mean(fr)) if len(fr) else None,
                "mean_k_actual": float(sub["k_actual"].mean()),
                "mean_ranked_len": float(sub["ranked_len"].mean()),
                "shortlist_jaccard": jaccard_mean(tops),
                "frozen_strict5_acc_mean": float(sub["acc_frozen_strict5"].mean())
                if "acc_frozen_strict5" in sub
                else None,
                "frozen_locked5_acc_mean": float(sub["acc_frozen_locked5"].mean())
                if "acc_frozen_locked5" in sub
                else None,
                "top_features": ";".join(f"{f}:{c/N_SEEDS:.2f}" for f, c in cnt.most_common(8)),
            }
        )
        print(
            f"  k={k:>2}: Acc={s_acc['mean']:.3f}±{s_acc['std']:.3f} "
            f"q05={s_acc['q05']:.3f} jaccard={summaries[-1]['shortlist_jaccard']:.3f} "
            f"ranked≈{summaries[-1]['mean_ranked_len']:.1f}"
        )
    return raw_df, pd.DataFrame(summaries), ranked_by_seed


def main():
    X, y, names, phys_ok, mech = load_pool()
    print(f"N={len(y)} pool={len(names)} seeds={N_SEEDS} K_GRID={K_GRID}")

    all_raw = []
    all_sum = []

    # Primary: n_test=8, mech_cap=2 (Strict G6 style)
    r, s, _ = run_setting(X, y, names, phys_ok, mech, N_TEST, mech_cap=2, tag="mechcap2")
    all_raw.append(r)
    all_sum.append(s)

    # Allow more features: no mech cap (still corr prune + clone guards)
    r2, s2, _ = run_setting(X, y, names, phys_ok, mech, N_TEST, mech_cap=None, tag="nocap")
    all_raw.append(r2)
    all_sum.append(s2)

    # Sensitivity: n_test=12, mech_cap=2
    r3, s3, _ = run_setting(X, y, names, phys_ok, mech, N_TEST_ALT, mech_cap=2, tag="mechcap2_nte12")
    all_raw.append(r3)
    all_sum.append(s3)

    raw_df = pd.concat(all_raw, ignore_index=True)
    sum_df = pd.concat(all_sum, ignore_index=True)
    raw_df.to_csv(OUT / "k_sweep_raw.csv", index=False)
    sum_df.to_csv(OUT / "k_sweep_summary.csv", index=False)
    raw_df.to_csv(OUT_MIRROR / "k_sweep_raw.csv", index=False)
    sum_df.to_csv(OUT_MIRROR / "k_sweep_summary.csv", index=False)

    # pivot Acc for primary setting
    piv = sum_df[sum_df.setting == "mechcap2"][["k", "acc_mean", "acc_q05", "acc_q50", "shortlist_jaccard", "mean_ranked_len"]].copy()
    piv.to_csv(OUT / "k_sweep_primary_pivot.csv", index=False)
    piv.to_csv(OUT_MIRROR / "k_sweep_primary_pivot.csv", index=False)

    payload = {
        "protocol": "leakage_free_select_rank_then_topk",
        "n_seeds": N_SEEDS,
        "n_test_primary": N_TEST,
        "k_grid": K_GRID,
        "gates": {"D_MIN": D_MIN, "Q_MAX": Q_MAX, "STAB_MIN": STAB_MIN, "N_PERM": N_PERM, "N_BOOT": N_BOOT},
        "settings": sorted(sum_df.setting.unique().tolist()),
        "primary_mechcap2": sum_df[sum_df.setting == "mechcap2"].to_dict(orient="records"),
        "nocap": sum_df[sum_df.setting == "nocap"].to_dict(orient="records"),
        "note": "Per seed: hold out test, rank features on train only, evaluate top-k. mech_cap=2 mirrors Strict G6; nocap relaxes mechanism diversity cap.",
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    (OUT_MIRROR / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("\nPRIMARY (mechcap2, n_test=8)")
    print(piv.to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
