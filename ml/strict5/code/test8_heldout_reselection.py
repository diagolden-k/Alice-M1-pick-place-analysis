#!/usr/bin/env python3
"""Reselect Strict-like features with teammate Test8 fully held out.

Answers:
  1) Where selection can leak (documented in report).
  2) After excluding Test8, which features pass / enter shortlist how often
     across repeated selection draws on the remaining 40 episodes.
"""
from __future__ import annotations

import json
import re
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent  # ml/strict5
ROOT = HERE.parents[2]  # repo root
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
LOCK = ROOT / "ml" / "frozen_protocol" / "LOCKED_FEATURES.json"
OUT = BUNDLE / "results" / "03_test8_heldout"
OUT.mkdir(parents=True, exist_ok=True)

THEIR_TEST = {10, 15, 18, 26, 30, 34, 47, 48}
STRICT5 = [
    "approach_track_err_std",
    "novel_finger_sync_at_grasplift_mean",
    "novel_lift_closure_slope",
    "novel_post_release_omega_max",
    "carry_right_vy_mean",
]

D_MIN = 0.55
Q_MAX = 0.10
P_MAX_RAW = 0.01
N_PERM_ONESHOT = 1000
N_PERM_FREQ = 400
N_BOOT_ONESHOT = 60
N_BOOT_FREQ = 25
BOOT_TOPK = 10
STAB_MIN = 0.35
CORR_THR = 0.70
N_FREQ_SEEDS = 40
SELECT_FRAC = 0.65  # within the 40 held-in episodes
SHORTLIST_K = 5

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


def physics_tag(name: str) -> tuple[bool, str]:
    if name in REJECT_EXACT:
        return False, "reject_exact"
    for pat in REJECT_PATTERNS:
        if re.search(pat, name):
            return False, "reject_pattern"
    for mech, cre in MECH_RULES:
        if cre.search(name):
            return True, mech
    if re.match(r"^(approach|grasp|lift|carry|place|retreat|global)_", name):
        return False, "reject_generic"
    if name.startswith(("cand_", "prop_", "novel_")):
        return False, "reject_unmapped"
    return False, "reject_unknown"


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


def permute_d_pvalue(x: np.ndarray, y: np.ndarray, n_perm: int, rng: np.random.Generator) -> tuple[float, float]:
    x = impute_1d(x)
    obs = abs(cohens_d(x, y))
    if obs < 1e-12:
        return obs, 1.0
    ge = 0
    y_work = y.copy()
    for _ in range(n_perm):
        rng.shuffle(y_work)
        if abs(cohens_d(x, y_work)) >= obs - 1e-15:
            ge += 1
    return obs, float((ge + 1) / (n_perm + 1))


def corr_matrix(X: np.ndarray) -> np.ndarray:
    Xc = X.astype(float).copy()
    for j in range(Xc.shape[1]):
        Xc[:, j] = impute_1d(Xc[:, j])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(Xc.T)
    return np.nan_to_num(c, nan=0.0)


def greedy_prune(abs_score: np.ndarray, corr: np.ndarray, thr: float) -> list[int]:
    order = np.argsort(abs_score)[::-1]
    kept: list[int] = []
    for j in order:
        if any(abs(corr[j, i]) >= thr for i in kept):
            continue
        kept.append(int(j))
    return kept


def make_logreg(C: float = 1.0) -> Pipeline:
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
        accs = []
        for tr, te in cv.split(X, y):
            accs.append(accuracy_score(y[te], make_logreg(C).fit(X[tr], y[tr]).predict(X[te])))
        m = float(np.mean(accs))
        if m > best:
            best, best_C = m, C
    return best_C


def load_pool():
    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    locked = lock["features"]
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
    phys_ok = np.array([physics_tag(n)[0] for n in names], bool)
    mech = [physics_tag(n)[1] for n in names]
    return df, X, y, ids, names, phys_ok, mech, locked


def coverage_ok(x: np.ndarray, n_req: int) -> bool:
    finite = np.isfinite(x)
    return int(finite.sum()) >= n_req and float(np.nanstd(x[finite])) > 1e-8 if finite.any() else False


def bootstrap_stab(X_sel, y_sel, cand_idx: list[int], n_boot: int, rng_seed: int) -> np.ndarray:
    """Selection frequency among cand_idx on selection rows only."""
    counts = np.zeros(X_sel.shape[1])
    if len(y_sel) < 8 or np.min(np.bincount(y_sel)) < 2:
        return counts
    sss = StratifiedShuffleSplit(
        n_splits=n_boot, train_size=min(0.65, 1.0 - 2.0 / len(y_sel)), random_state=rng_seed
    )
    try:
        splits = list(sss.split(np.zeros(len(y_sel)), y_sel))
    except ValueError:
        return counts
    for tr, _ in splits:
        d = np.array([abs(cohens_d(X_sel[tr, j], y_sel[tr])) for j in cand_idx])
        eligible = np.where(d >= D_MIN)[0]
        if len(eligible) == 0:
            continue
        cols = [cand_idx[i] for i in eligible]
        corr = corr_matrix(X_sel[tr][:, cols])
        kept = greedy_prune(d[eligible], corr, CORR_THR)[:BOOT_TOPK]
        for li in kept:
            counts[cand_idx[eligible[li]]] += 1
    return counts / float(n_boot)


def select_strict_on_rows(
    X: np.ndarray,
    y: np.ndarray,
    names: list[str],
    phys_ok: np.ndarray,
    mech: list[str],
    locked: list[str],
    n_perm: int,
    n_boot: int,
    rng: np.random.Generator,
    boot_seed: int,
) -> dict:
    n = len(y)
    n_req = max(8, int(0.8 * n))
    g1 = np.array([coverage_ok(X[:, j], n_req) for j in range(X.shape[1])], bool)

    # |d| + permute only physics-ok ∩ g1 (and soft: |d| candidates get p; others p=1)
    abs_d = np.zeros(X.shape[1])
    raw_p = np.ones(X.shape[1])
    phys_g1 = np.where(g1 & phys_ok)[0]
    for j in phys_g1:
        d_obs, p = permute_d_pvalue(X[:, j], y, n_perm, rng)
        abs_d[j] = d_obs
        raw_p[j] = p
    # also compute |d| for non-physics g1 (diagnostics only, no FDR family)
    for j in np.where(g1 & ~phys_ok)[0]:
        abs_d[j] = abs(cohens_d(impute_1d(X[:, j]), y))

    q_phys = np.ones(X.shape[1])
    if len(phys_g1):
        q_sub = bh_fdr(raw_p[phys_g1])
        for i, j in enumerate(phys_g1):
            q_phys[j] = q_sub[i]

    stab = bootstrap_stab(X, y, list(phys_g1), n_boot, boot_seed)

    rows = []
    for j, name in enumerate(names):
        g2 = bool(g1[j] and abs_d[j] >= D_MIN)
        g3 = bool(g2 and phys_ok[j] and q_phys[j] <= Q_MAX)
        g3_raw = bool(g2 and phys_ok[j] and raw_p[j] <= P_MAX_RAW)
        g4 = bool(stab[j] >= STAB_MIN)
        pass_strict = bool(g1[j] and g2 and g3 and g4 and phys_ok[j])
        pass_strong = bool(g1[j] and g2 and phys_ok[j] and (g3 or g3_raw) and stab[j] >= 0.25)
        rows.append(
            {
                "feature": name,
                "mechanism": mech[j],
                "physics_ok": bool(phys_ok[j]),
                "g1": bool(g1[j]),
                "abs_d": float(abs_d[j]),
                "perm_p": float(raw_p[j]),
                "perm_q": float(q_phys[j]),
                "stab": float(stab[j]),
                "pass_strict": pass_strict,
                "pass_strong": pass_strong,
                "in_locked": name in locked,
                "in_orig_strict5": name in STRICT5,
            }
        )
    gate = pd.DataFrame(rows)

    # Prefer STRICT survivors for shortlist; else STRONG
    surv = gate[gate["pass_strict"]].copy()
    tier = "STRICT"
    if surv.empty:
        surv = gate[gate["pass_strong"]].copy()
        tier = "STRONG"
    shortlist: list[str] = []
    if not surv.empty:
        surv_names = surv["feature"].tolist()
        surv_idx = [names.index(n) for n in surv_names]
        corr = corr_matrix(X[:, surv_idx])
        score = surv["stab"].to_numpy(float) * 10 + surv["abs_d"].to_numpy(float)
        kept = greedy_prune(score, corr, CORR_THR)
        cand = [surv_names[i] for i in kept]
        mech_count: dict[str, int] = {}
        # order by stab then |d|
        ordered = (
            gate[gate["feature"].isin(cand)]
            .sort_values(["stab", "abs_d"], ascending=False)["feature"]
            .tolist()
        )
        for f in ordered:
            m = gate.loc[gate.feature == f, "mechanism"].iloc[0]
            if mech_count.get(m, 0) >= 2:
                continue
            # clone guards
            if f == "novel_finger_sync_mean" and any(
                x in shortlist for x in ("novel_finger_sync_rms", "novel_finger_sync_at_grasplift_mean")
            ):
                continue
            if f == "novel_finger_sync_std" and any(
                x in shortlist
                for x in (
                    "novel_finger_sync_rms",
                    "novel_finger_sync_mean",
                    "novel_finger_sync_at_grasplift_mean",
                )
            ):
                continue
            if f == "novel_post_release_omega_mean" and "novel_post_release_omega_max" in shortlist:
                continue
            if f == "carry_right_dy" and "carry_right_vy_mean" in shortlist:
                continue
            shortlist.append(f)
            mech_count[m] = mech_count.get(m, 0) + 1
            if len(shortlist) >= SHORTLIST_K:
                break

    return {"tier": tier, "gate": gate, "shortlist": shortlist, "n_select": int(n)}


def eval_features(X, y, feats, train_idx, test_idx, names):
    cols = [names.index(f) for f in feats]
    Xt, Xte = X[train_idx][:, cols], X[test_idx][:, cols]
    yt, yte = y[train_idx], y[test_idx]
    if len(np.unique(yt)) < 2 or len(yte) == 0:
        return None
    C = tune_C(Xt, yt)
    pred = make_logreg(C).fit(Xt, yt).predict(Xte)
    return {
        "acc": float(accuracy_score(yte, pred)),
        "bal": float(balanced_accuracy_score(yte, pred)),
        "fail_recall": float(recall_score(yte, pred, pos_label=0, zero_division=0)),
        "C": C,
        "n_test": int(len(yte)),
    }


def main():
    df, X, y, ids, names, phys_ok, mech, locked = load_pool()
    hold_mask = np.isin(ids, list(THEIR_TEST))
    train_pool = np.where(~hold_mask)[0]
    test_idx = np.where(hold_mask)[0]
    print(
        f"pool={len(names)} held_in={len(train_pool)} test8={len(test_idx)} "
        f"test_labels={dict(zip(*np.unique(y[test_idx], return_counts=True)))}"
    )

    # ---- One-shot STRICT on all 40 ----
    print("One-shot STRICT on 40 held-in episodes...")
    rng = np.random.default_rng(42)
    oneshot = select_strict_on_rows(
        X[train_pool],
        y[train_pool],
        names,
        phys_ok,
        mech,
        locked,
        n_perm=N_PERM_ONESHOT,
        n_boot=N_BOOT_ONESHOT,
        rng=rng,
        boot_seed=42,
    )
    g = oneshot["gate"].sort_values(["pass_strict", "stab", "abs_d"], ascending=False)
    g.to_csv(OUT / "oneshot_gate_diagnostics.csv", index=False)
    print(f"  tier={oneshot['tier']} shortlist={oneshot['shortlist']}")
    print(f"  n_pass_strict={int(g.pass_strict.sum())} n_pass_strong={int(g.pass_strong.sum())}")

    # score Test8 with oneshot shortlist / orig strict5 / locked
    score_rows = []
    for label, feats in [
        ("oneshot_shortlist", oneshot["shortlist"]),
        ("orig_strict5", STRICT5),
        ("locked5", locked),
    ]:
        if not feats:
            continue
        m = eval_features(X, y, feats, train_pool, test_idx, names)
        if m:
            m["set"] = label
            m["features"] = ",".join(feats)
            score_rows.append(m)
            print(f"  Test8 Acc {label}={m['acc']:.3f}")
    pd.DataFrame(score_rows).to_csv(OUT / "test8_scores.csv", index=False)

    # ---- Frequency: repeated selection draws within the 40 ----
    print(f"Frequency over {N_FREQ_SEEDS} selection draws (frac={SELECT_FRAC})...")
    short_counts: Counter[str] = Counter()
    strict_counts: Counter[str] = Counter()
    strong_counts: Counter[str] = Counter()
    shortlists = []
    tiers = []
    for seed in range(N_FREQ_SEEDS):
        sss = StratifiedShuffleSplit(
            n_splits=1, train_size=SELECT_FRAC, random_state=1000 + seed
        )
        # split within train_pool indices
        y_pool = y[train_pool]
        local_tr, _ = next(sss.split(np.zeros(len(train_pool)), y_pool))
        sel_idx = train_pool[local_tr]
        rng_s = np.random.default_rng(2000 + seed)
        res = select_strict_on_rows(
            X[sel_idx],
            y[sel_idx],
            names,
            phys_ok,
            mech,
            locked,
            n_perm=N_PERM_FREQ,
            n_boot=N_BOOT_FREQ,
            rng=rng_s,
            boot_seed=3000 + seed,
        )
        tiers.append(res["tier"])
        shortlists.append(res["shortlist"])
        for f in res["shortlist"]:
            short_counts[f] += 1
        gate = res["gate"]
        for f in gate.loc[gate.pass_strict, "feature"]:
            strict_counts[f] += 1
        for f in gate.loc[gate.pass_strong, "feature"]:
            strong_counts[f] += 1
        if (seed + 1) % 5 == 0:
            print(f"  seed {seed+1}/{N_FREQ_SEEDS} shortlist={res['shortlist']}")

    n_seeds = float(N_FREQ_SEEDS)
    freq_rows = []
    all_feats = set(short_counts) | set(strict_counts) | set(STRICT5) | set(locked)
    for f in sorted(all_feats, key=lambda x: (-short_counts[x], -strict_counts[x], x)):
        freq_rows.append(
            {
                "feature": f,
                "shortlist_freq": short_counts[f] / n_seeds,
                "shortlist_count": short_counts[f],
                "pass_strict_freq": strict_counts[f] / n_seeds,
                "pass_strict_count": strict_counts[f],
                "pass_strong_freq": strong_counts[f] / n_seeds,
                "in_orig_strict5": f in STRICT5,
                "in_locked5": f in locked,
                "in_oneshot_shortlist": f in oneshot["shortlist"],
                "mechanism": mech[names.index(f)] if f in names else "",
            }
        )
    freq_df = pd.DataFrame(freq_rows).sort_values(
        ["shortlist_freq", "pass_strict_freq"], ascending=False
    )
    freq_df.to_csv(OUT / "selection_frequency.csv", index=False)

    # Jaccard of shortlists across seeds
    jacc = []
    for i in range(N_FREQ_SEEDS):
        for j in range(i + 1, N_FREQ_SEEDS):
            a, b = set(shortlists[i]), set(shortlists[j])
            if not a and not b:
                continue
            jacc.append(len(a & b) / len(a | b))
    mean_j = float(np.mean(jacc)) if jacc else float("nan")

    # co-occurrence with orig strict5
    strict5_in = [sum(1 for f in STRICT5 if f in sl) / 5.0 for sl in shortlists]

    payload = {
        "held_out_test8": sorted(THEIR_TEST),
        "n_held_in": int(len(train_pool)),
        "oneshot": {
            "tier": oneshot["tier"],
            "shortlist": oneshot["shortlist"],
            "n_pass_strict": int(g.pass_strict.sum()),
            "n_pass_strong": int(g.pass_strong.sum()),
            "orig_strict5_still_strict": [
                f for f in STRICT5 if bool(g.loc[g.feature == f, "pass_strict"].iloc[0])
            ],
            "orig_strict5_gate": g[g.feature.isin(STRICT5)][
                ["feature", "abs_d", "perm_p", "perm_q", "stab", "pass_strict", "pass_strong"]
            ].to_dict(orient="records"),
        },
        "frequency": {
            "n_seeds": N_FREQ_SEEDS,
            "select_frac": SELECT_FRAC,
            "n_perm": N_PERM_FREQ,
            "n_boot": N_BOOT_FREQ,
            "mean_shortlist_jaccard": mean_j,
            "mean_orig_strict5_coverage": float(np.mean(strict5_in)),
            "tier_counts": dict(Counter(tiers)),
            "top_shortlist_freq": freq_df.head(20).to_dict(orient="records"),
            "orig_strict5_freq": freq_df[freq_df.in_orig_strict5].to_dict(orient="records"),
        },
        "test8_scores": score_rows,
        "leakage_notes": [
            "Original Strict5 gates used explore labels from the same 48 (soft leakage).",
            "G4 bootstrap in select_strict_feature_shortlist.py resampled ALL 48, including confirm/test-like episodes.",
            "Univariate LOO diagnostics used all 48 (secondary, not hard gate).",
            "Locked5 / novel bank were designed with knowledge of this batch.",
            "This script holds Test8 out of selection entirely; remaining soft leakage is among the 40.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("mean shortlist Jaccard", mean_j)
    print("orig Strict5 coverage in shortlists", float(np.mean(strict5_in)))
    print("top freqs:")
    print(freq_df.head(12).to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
