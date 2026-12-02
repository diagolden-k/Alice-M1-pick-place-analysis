#!/usr/bin/env python3
"""Which episodes get misclassified under fixed vs free-select × n_test.

Tracks per-episode error rate = P(wrong | episode in test) across stratified
holdouts for:
  - fixed Strict5
  - fixed Locked5
  - free Strict-like selection on train only (top-5, mech_cap=2)
"""
from __future__ import annotations

import json
import re
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent
ROOT = HERE.parents[2]
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
OUT = BUNDLE / "results" / "06_episode_errors"
OUT.mkdir(parents=True, exist_ok=True)
OUT_MIRROR = ROOT / "ml" / "outputs" / "episode_errors"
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
THEIR_TEST = {10, 15, 18, 26, 30, 34, 47, 48}

N_TEST_GRID = [4, 8, 12, 16, 20]
N_SEEDS_FIXED = 80
N_SEEDS_FREE = 24
K_FREE = 5

D_MIN = 0.55
Q_MAX = 0.10
CORR_THR = 0.70
STAB_MIN = 0.35
N_PERM = 250
N_BOOT = 15
BOOT_TOPK = 10
MECH_CAP = 2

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


def select_ranked(X, y, names, phys_ok, mech, rng, boot_seed):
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
        return tier, []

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
        if mc.get(m, 0) >= MECH_CAP:
            continue
        ranked.append(f)
        mc[m] = mc.get(m, 0) + 1
    return tier, ranked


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
    eps = df["episode"].to_numpy(int)
    phys_ok = np.array([physics_tag(n)[0] for n in names])
    mech = [physics_tag(n)[1] for n in names]
    return X, y, eps, names, phys_ok, mech


def cols_of(feats, names):
    return [names.index(f) for f in feats]


def predict_split(X, y, names, feats, tr, te):
    if not feats:
        return None, None
    c = cols_of(feats, names)
    Xt, Xte = X[tr][:, c], X[te][:, c]
    yt, yte = y[tr], y[te]
    if len(np.unique(yt)) < 2:
        return None, None
    C = tune_C(Xt, yt)
    pred = make(C).fit(Xt, yt).predict(Xte)
    return pred, yte


def run_holdouts(X, y, eps, names, phys_ok, mech, protocol: str):
    """Return raw trial rows and per-(n_test, episode) aggregates."""
    n = len(y)
    raw_rows = []
    n_seeds = N_SEEDS_FIXED if protocol.startswith("fixed") else N_SEEDS_FREE
    print(f"\n=== {protocol} seeds={n_seeds} ===")

    for n_test in N_TEST_GRID:
        for seed in range(n_seeds):
            sss = StratifiedShuffleSplit(
                n_splits=1,
                test_size=n_test / n,
                random_state=30000 + seed + n_test * 101 + (0 if "strict" in protocol else 7),
            )
            tr, te = next(sss.split(np.zeros(n), y))
            if protocol == "fixed_strict5":
                feats = STRICT5
                tier = "FIXED"
            elif protocol == "fixed_locked5":
                feats = LOCKED5
                tier = "FIXED"
            else:
                rng = np.random.default_rng(40000 + seed + n_test * 17)
                tier, ranked = select_ranked(
                    X[tr], y[tr], names, phys_ok, mech, rng, 50000 + seed + n_test
                )
                feats = ranked[:K_FREE]
                if not feats:
                    # fallback: strongest |d| phys features
                    dabs = [abs(cohens_d(X[tr, j], y[tr])) for j in range(X.shape[1])]
                    order = np.argsort(dabs)[::-1]
                    feats = [names[i] for i in order if phys_ok[i]][:K_FREE]
                    tier = "FALLBACK_D"

            pred, yte = predict_split(X, y, names, feats, tr, te)
            if pred is None:
                continue
            for i_loc, idx in enumerate(te):
                ep = int(eps[idx])
                yt = int(yte[i_loc])
                yp = int(pred[i_loc])
                wrong = int(yt != yp)
                err_type = "ok"
                if wrong:
                    err_type = "FP" if (yt == 0 and yp == 1) else "FN"  # fail→succ / succ→fail
                raw_rows.append(
                    {
                        "protocol": protocol,
                        "n_test": n_test,
                        "seed": seed,
                        "tier": tier,
                        "episode": ep,
                        "label": yt,
                        "pred": yp,
                        "wrong": wrong,
                        "err_type": err_type,
                        "in_their_test8": int(ep in THEIR_TEST),
                        "features": ",".join(feats),
                    }
                )
        print(f"  n_test={n_test} done")
    return pd.DataFrame(raw_rows)


def run_loo(X, y, eps, names, protocol: str, feats: list[str]):
    rows = []
    loo = LeaveOneOut()
    for tr, te in loo.split(X):
        pred, yte = predict_split(X, y, names, feats, tr, te)
        if pred is None:
            continue
        ep = int(eps[te[0]])
        yt, yp = int(yte[0]), int(pred[0])
        wrong = int(yt != yp)
        err_type = "ok"
        if wrong:
            err_type = "FP" if (yt == 0 and yp == 1) else "FN"
        rows.append(
            {
                "protocol": protocol,
                "episode": ep,
                "label": yt,
                "pred": yp,
                "wrong": wrong,
                "err_type": err_type,
                "in_their_test8": int(ep in THEIR_TEST),
            }
        )
    return pd.DataFrame(rows)


def aggregate_episode(raw: pd.DataFrame) -> pd.DataFrame:
    gcols = ["protocol", "n_test", "episode", "label"]
    rows = []
    for keys, g in raw.groupby(gcols, sort=True):
        protocol, n_test, episode, label = keys
        n = len(g)
        nw = int(g.wrong.sum())
        n_fp = int((g.err_type == "FP").sum())
        n_fn = int((g.err_type == "FN").sum())
        rows.append(
            {
                "protocol": protocol,
                "n_test": int(n_test),
                "episode": int(episode),
                "label": int(label),
                "n_as_test": n,
                "n_wrong": nw,
                "error_rate": nw / n if n else np.nan,
                "n_fp": n_fp,
                "n_fn": n_fn,
                "in_their_test8": int(episode in THEIR_TEST),
            }
        )
    return pd.DataFrame(rows)


def aggregate_overall(raw: pd.DataFrame) -> pd.DataFrame:
    """Pool across n_test for a protocol-level hardness ranking."""
    rows = []
    for (protocol, episode, label), g in raw.groupby(["protocol", "episode", "label"]):
        n = len(g)
        nw = int(g.wrong.sum())
        rows.append(
            {
                "protocol": protocol,
                "episode": int(episode),
                "label": int(label),
                "n_as_test": n,
                "n_wrong": nw,
                "error_rate": nw / n if n else np.nan,
                "n_fp": int((g.err_type == "FP").sum()),
                "n_fn": int((g.err_type == "FN").sum()),
                "in_their_test8": int(episode in THEIR_TEST),
                "mean_n_test_when_wrong": float(g.loc[g.wrong == 1, "n_test"].mean())
                if nw
                else np.nan,
            }
        )
    return pd.DataFrame(rows).sort_values(["protocol", "error_rate", "n_wrong"], ascending=[True, False, False])


def pivot_hardness(overall: pd.DataFrame) -> pd.DataFrame:
    """Wide table: episode × protocol error rates."""
    protocols = sorted(overall.protocol.unique())
    base = overall[["episode", "label", "in_their_test8"]].drop_duplicates("episode")
    for p in protocols:
        sub = overall[overall.protocol == p][["episode", "error_rate", "n_wrong", "n_as_test"]].rename(
            columns={
                "error_rate": f"err_{p}",
                "n_wrong": f"nwrong_{p}",
                "n_as_test": f"ntest_{p}",
            }
        )
        base = base.merge(sub, on="episode", how="left")
    # mean across protocols that exist
    err_cols = [c for c in base.columns if c.startswith("err_")]
    base["err_mean"] = base[err_cols].mean(axis=1)
    base["hard_any"] = (base[err_cols] >= 0.35).any(axis=1).astype(int)
    base["hard_all"] = (base[err_cols] >= 0.35).all(axis=1).astype(int)
    return base.sort_values("err_mean", ascending=False)


def ntest_sensitivity(ep_by_nt: pd.DataFrame) -> pd.DataFrame:
    """For each protocol+episode, does error_rate rise/fall with n_test?"""
    rows = []
    for (protocol, episode), g in ep_by_nt.groupby(["protocol", "episode"]):
        g = g.sort_values("n_test")
        if len(g) < 2:
            continue
        # Spearman-like: correlate n_test with error_rate
        x = g.n_test.to_numpy(float)
        yv = g.error_rate.to_numpy(float)
        if np.std(yv) < 1e-12:
            corr = 0.0
        else:
            corr = float(np.corrcoef(x, yv)[0, 1])
        rows.append(
            {
                "protocol": protocol,
                "episode": int(episode),
                "label": int(g.label.iloc[0]),
                "err_n4": float(g.loc[g.n_test == 4, "error_rate"].iloc[0])
                if (g.n_test == 4).any()
                else np.nan,
                "err_n8": float(g.loc[g.n_test == 8, "error_rate"].iloc[0])
                if (g.n_test == 8).any()
                else np.nan,
                "err_n20": float(g.loc[g.n_test == 20, "error_rate"].iloc[0])
                if (g.n_test == 20).any()
                else np.nan,
                "corr_ntest_err": corr,
                "delta_n4_minus_n20": float(
                    (g.loc[g.n_test == 4, "error_rate"].iloc[0] if (g.n_test == 4).any() else np.nan)
                    - (g.loc[g.n_test == 20, "error_rate"].iloc[0] if (g.n_test == 20).any() else np.nan)
                ),
            }
        )
    return pd.DataFrame(rows)


def main():
    X, y, eps, names, phys_ok, mech = load_pool()
    print(f"N={len(y)} pool={len(names)} n_test={N_TEST_GRID}")

    raw_parts = []
    for protocol in ("fixed_strict5", "fixed_locked5", "free_select"):
        raw_parts.append(run_holdouts(X, y, eps, names, phys_ok, mech, protocol))
    raw = pd.concat(raw_parts, ignore_index=True)
    raw.to_csv(OUT / "trial_predictions.csv", index=False)

    ep_by_nt = aggregate_episode(raw)
    ep_by_nt.to_csv(OUT / "episode_error_by_ntest.csv", index=False)

    overall = aggregate_overall(raw)
    overall.to_csv(OUT / "episode_error_overall.csv", index=False)

    wide = pivot_hardness(overall)
    wide.to_csv(OUT / "episode_hardness_wide.csv", index=False)

    sens = ntest_sensitivity(ep_by_nt)
    sens.to_csv(OUT / "episode_ntest_sensitivity.csv", index=False)

    # LOO fixed
    loo_s = run_loo(X, y, eps, names, "loo_strict5", STRICT5)
    loo_l = run_loo(X, y, eps, names, "loo_locked5", LOCKED5)
    loo = pd.concat([loo_s, loo_l], ignore_index=True)
    loo.to_csv(OUT / "loo_predictions.csv", index=False)

    # Acc summary by protocol × n_test
    acc_rows = []
    for (protocol, n_test, seed), g in raw.groupby(["protocol", "n_test", "seed"]):
        acc_rows.append(
            {
                "protocol": protocol,
                "n_test": int(n_test),
                "seed": int(seed),
                "acc": 1.0 - g.wrong.mean(),
                "n_wrong": int(g.wrong.sum()),
            }
        )
    acc_df = pd.DataFrame(acc_rows)
    acc_sum = (
        acc_df.groupby(["protocol", "n_test"])
        .agg(
            acc_mean=("acc", "mean"),
            acc_std=("acc", "std"),
            acc_q05=("acc", lambda s: float(np.quantile(s, 0.05))),
            acc_min=("acc", "min"),
            n=("acc", "count"),
        )
        .reset_index()
    )
    acc_sum.to_csv(OUT / "acc_by_protocol_ntest.csv", index=False)

    # Top hard episodes
    hard = wide.head(15)
    print("\nTop hard episodes (mean error_rate across protocols):")
    print(
        hard[
            ["episode", "label", "in_their_test8", "err_fixed_strict5", "err_fixed_locked5", "err_free_select", "err_mean"]
        ].to_string(index=False)
    )

    loo_wrong = loo[loo.wrong == 1].sort_values(["protocol", "episode"])
    print("\nLOO misclassified:")
    print(loo_wrong[["protocol", "episode", "label", "pred", "err_type"]].to_string(index=False))

    # Consensus hard: err>=0.3 in at least 2 protocols
    consensus = wide[
        (wide.filter(like="err_").ge(0.30).sum(axis=1) >= 2)
    ].sort_values("err_mean", ascending=False)

    # Error type mix
    et = (
        raw[raw.wrong == 1]
        .groupby(["protocol", "n_test", "err_type"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    et.to_csv(OUT / "error_type_counts.csv", index=False)

    payload = {
        "n": int(len(y)),
        "n_test_grid": N_TEST_GRID,
        "n_seeds_fixed": N_SEEDS_FIXED,
        "n_seeds_free": N_SEEDS_FREE,
        "protocols": ["fixed_strict5", "fixed_locked5", "free_select"],
        "acc_summary": acc_sum.to_dict(orient="records"),
        "top_hard_episodes": hard.to_dict(orient="records"),
        "consensus_hard": consensus.head(20).to_dict(orient="records"),
        "loo_wrong": loo_wrong.to_dict(orient="records"),
        "note": "error_rate = P(misclassified | episode appears in stratified test). free_select = train-only Strict-like gates, top-5.",
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")

    for f in OUT.iterdir():
        if f.is_file():
            (OUT_MIRROR / f.name).write_bytes(f.read_bytes())

    print("\nAcc by protocol × n_test:")
    print(acc_sum.to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
