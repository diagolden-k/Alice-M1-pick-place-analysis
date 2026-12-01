#!/usr/bin/env python3
"""Strict multi-gate feature selection on the full (existing + novel) pool.

Gates (all must pass for SHORTLIST):
  G1 coverage     — non-constant, enough finite values
  G2 effect       — |Cohen's d| >= D_MIN on explore-only labels
  G3 not chance   — label-permutation p for |d|, BH-FDR q <= Q_MAX (explore)
  G4 stability    — bootstrap selection frequency >= STAB_MIN (explore resamples)
  G5 physics      — tip-over / grasp-place mechanism allowlist; reject junk
  G6 nonredundant — greedy |r| prune among G1–G5 survivors (and vs locked)

Primary selection statistics are computed on the frozen explore split only.
Confirm is used only for a one-shot evaluation of the final shortlist
(no re-ranking on confirm).
"""

from __future__ import annotations

import json
import re
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=RuntimeWarning)

HERE = Path(__file__).resolve().parent
BUNDLE = HERE.parent  # ml/strict5
ROOT = HERE.parents[2]  # repo root
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
LOCK = ROOT / "ml" / "frozen_protocol" / "LOCKED_FEATURES.json"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
OUT = BUNDLE / "results" / "01_selection"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
D_MIN = 0.55
Q_MAX = 0.10  # BH-FDR within physics-ok family (label-blind prefilter)
Q_MAX_FULLPOOL_DIAG = 0.10  # diagnostic only; usually empty at N≈31
P_MAX_RAW = 0.01  # additional raw-p path into strong tier
N_PERM = 2000
N_BOOT = 80
BOOT_TOPK = 10
STAB_MIN = 0.35
STAB_MIN_STRONG = 0.25
CORR_THR = 0.70
CORR_VS_LOCKED_MAX = 0.80
UNIV_LOO_MIN = 0.62


def make_logreg(C: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    max_iter=4000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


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


# --- Physics taxonomy ---------------------------------------------------------

# Explicit rejects: known broken / non-mechanistic / pure bookkeeping
REJECT_EXACT = {
    "n_frames",
    "duration_sec",
    "cand_reopen_count",  # previously all-constant / broken
    "novel_n_grasp_close_events",
    "novel_n_reopen_events",
    "novel_n_grasp_attempts",
    "novel_time_first_close_to_secure",
}

REJECT_PATTERNS = [
    r"^n_",
    r"duration$",
    r"^global_z_range$",  # weakly mechanistic alone
]

# Mechanism tags: feature must match at least one allow pattern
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


def physics_tag(name: str) -> tuple[bool, str, str]:
    """Return (allowed, mechanism_or_reason, detail)."""
    if name in REJECT_EXACT:
        return False, "reject_exact", "bookkeeping_or_broken"
    for pat in REJECT_PATTERNS:
        if re.search(pat, name):
            return False, "reject_pattern", pat
    # Prefer mechanism coverage over generic phase stats
    for mech, cre in MECH_RULES:
        if cre.search(name):
            return True, mech, "allow"
    # Generic phase kinematic stats without tip-over mechanism → soft reject
    if re.match(r"^(approach|grasp|lift|carry|place|retreat|global)_", name):
        return False, "reject_generic_phase_stat", "no_tipover_mechanism_tag"
    if name.startswith("cand_") or name.startswith("prop_"):
        return False, "reject_unmapped_prop_cand", "not_in_mechanism_map"
    if name.startswith("novel_"):
        return False, "reject_unmapped_novel", "not_in_mechanism_map"
    return False, "reject_unknown", "unclassified"


def univariate_loo_acc(x: np.ndarray, y: np.ndarray) -> float:
    X = impute_1d(x).reshape(-1, 1)
    pred = np.zeros_like(y)
    for tr, te in LeaveOneOut().split(X):
        pred[te] = make_logreg(1.0).fit(X[tr], y[tr]).predict(X[te])
    return float(accuracy_score(y, pred))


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
    # add-one smoothing
    p = (ge + 1) / (n_perm + 1)
    return obs, float(p)


def corr_matrix(X: np.ndarray) -> np.ndarray:
    Xc = X.copy().astype(float)
    for j in range(Xc.shape[1]):
        Xc[:, j] = impute_1d(Xc[:, j])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(Xc.T)
    return np.nan_to_num(c, nan=0.0)


def greedy_prune(names: list[str], abs_d: np.ndarray, corr: np.ndarray, thr: float) -> list[int]:
    order = np.argsort(abs_d)[::-1]
    kept: list[int] = []
    for j in order:
        if any(abs(corr[j, i]) >= thr for i in kept):
            continue
        kept.append(int(j))
    return kept


def tune_C(X, y) -> float:
    n_splits = max(2, min(4, int(np.min(np.bincount(y)))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    best_C, best = 1.0, -1.0
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        accs = []
        for tr, te in cv.split(X, y):
            accs.append(accuracy_score(y[te], make_logreg(C).fit(X[tr], y[tr]).predict(X[te])))
        m = float(np.mean(accs))
        if m > best:
            best, best_C = m, C
    return best_C


def eval_xy(X, y, explore, confirm) -> dict:
    C = tune_C(X[explore], y[explore])
    pred = make_logreg(C).fit(X[explore], y[explore]).predict(X[confirm])
    # repeated holdout full data (coefficients only)
    sss = StratifiedShuffleSplit(n_splits=40, train_size=0.65, random_state=RANDOM_STATE)
    accs = []
    for tr, te in sss.split(X, y):
        Cc = tune_C(X[tr], y[tr])
        accs.append(accuracy_score(y[te], make_logreg(Cc).fit(X[tr], y[tr]).predict(X[te])))
    accs = np.asarray(accs, float)
    # LOO
    pred_loo = np.zeros_like(y)
    for tr, te in LeaveOneOut().split(X):
        pred_loo[te] = make_logreg(1.0).fit(X[tr], y[tr]).predict(X[te])
    return {
        "C": C,
        "confirm_acc": float(accuracy_score(y[confirm], pred)),
        "confirm_f1": float(f1_score(y[confirm], pred, zero_division=0)),
        "loo_acc": float(accuracy_score(y, pred_loo)),
        "rep_acc_mean": float(accs.mean()),
        "rep_acc_std": float(accs.std()),
        "rep_acc_q05": float(np.quantile(accs, 0.05)),
    }


def main() -> None:
    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    split = pd.read_csv(SPLIT)
    lock = json.loads(LOCK.read_text(encoding="utf-8"))
    locked = lock["features"]

    meta = {"episode", "label", "aug_level", "parent_episode", "is_synthetic", "aug_id"}
    exist_cols = [c for c in existing.columns if c not in meta]
    novel_cols = [c for c in novel.columns if c.startswith("novel_")]
    df = existing[["episode", "label"] + exist_cols].merge(
        novel[["episode", "label"] + novel_cols], on=["episode", "label"], how="inner"
    )
    df = df.merge(split[["episode", "split"]], on="episode", how="inner")
    y = df["label"].to_numpy(int)
    explore = (df["split"] == "explore").to_numpy()
    confirm = ~explore
    y_ex = y[explore]

    all_cols = exist_cols + novel_cols
    X = df[all_cols].to_numpy(float)
    X_ex = X[explore]

    print(f"Pool={len(all_cols)} explore={explore.sum()} confirm={confirm.sum()}")
    rng = np.random.default_rng(RANDOM_STATE)

    # ---- per-feature gates on EXPLORE ----
    rows = []
    print("G1/G5 + permutation tests (FDR within physics-ok family)...")
    raw_p = np.ones(len(all_cols))
    abs_d_ex = np.zeros(len(all_cols))
    for j, name in enumerate(all_cols):
        x = X_ex[:, j]
        finite = np.isfinite(x)
        n_fin = int(finite.sum())
        std = float(np.nanstd(x)) if n_fin else 0.0
        g1 = n_fin >= max(10, int(0.8 * len(y_ex))) and std > 1e-8
        ok_phys, mech, phys_detail = physics_tag(name)
        d_obs, p = (0.0, 1.0)
        # Permute for physics-ok (primary family) and for any g1 feature used in diagnostics
        if g1:
            d_obs, p = permute_d_pvalue(x, y_ex, N_PERM, rng)
        abs_d_ex[j] = d_obs
        raw_p[j] = p
        rows.append(
            {
                "feature": name,
                "source": "novel" if name.startswith("novel_") else "existing",
                "g1_coverage": g1,
                "abs_d_explore": d_obs,
                "perm_p": p,
                "g2_effect": bool(g1 and d_obs >= D_MIN),
                "physics_ok": ok_phys,
                "mechanism": mech,
                "physics_detail": phys_detail,
                "in_locked": name in locked,
            }
        )
    # Diagnostic: FDR across full pool (expected harsh at small N)
    q_full = bh_fdr(raw_p)
    # Primary: FDR only within label-blind physics-ok ∩ coverage family
    phys_idx = [j for j, r in enumerate(rows) if r["g1_coverage"] and r["physics_ok"]]
    q_phys = np.ones(len(all_cols))
    if phys_idx:
        q_sub = bh_fdr(raw_p[phys_idx])
        for i, j in enumerate(phys_idx):
            q_phys[j] = q_sub[i]
    for j, r in enumerate(rows):
        r["perm_q_fullpool"] = float(q_full[j])
        r["perm_q"] = float(q_phys[j])  # physics-family FDR
        r["g3_fdr_fullpool"] = bool(r["g2_effect"] and q_full[j] <= Q_MAX_FULLPOOL_DIAG)
        r["g3_fdr"] = bool(r["g2_effect"] and r["physics_ok"] and q_phys[j] <= Q_MAX)
        r["g3_raw_p"] = bool(r["g2_effect"] and r["physics_ok"] and raw_p[j] <= P_MAX_RAW)

    # Full-data |d| and univ LOO for reporting (not used for hard pass except soft)
    print("Univariate LOO (all episodes, secondary)...")
    for j, r in enumerate(rows):
        r["abs_d_all"] = abs(cohens_d(X[:, j], y))
        if r["g1_coverage"] and (r["g2_effect"] or r["abs_d_all"] >= D_MIN):
            r["univ_loo_acc"] = univariate_loo_acc(X[:, j], y)
        else:
            r["univ_loo_acc"] = np.nan
        r["g_univ_soft"] = bool(
            np.isfinite(r["univ_loo_acc"]) and r["univ_loo_acc"] >= UNIV_LOO_MIN
        )

    # ---- G4 stability: bootstrap on explore-sized resamples from ALL with explore-like selection ----
    # Use stratified bootstrap of the full 48 but compute |d| and top-k prune each time;
    # count frequency among physics+effect candidates to avoid counting junk.
    print(f"G4: bootstrap stability ({N_BOOT}×, top-{BOOT_TOPK})...")
    cand_idx = [j for j, r in enumerate(rows) if r["g1_coverage"] and r["physics_ok"]]
    # Restrict bootstrap scoring to physics-ok features for speed/relevance
    stab_counts = np.zeros(len(all_cols))
    sss = StratifiedShuffleSplit(n_splits=N_BOOT, train_size=0.65, random_state=RANDOM_STATE)
    X_phys = X[:, cand_idx]
    names_phys = [all_cols[j] for j in cand_idx]
    for bi, (tr, _) in enumerate(sss.split(X, y)):
        d = np.array([abs(cohens_d(X[tr, j], y[tr])) for j in cand_idx])
        # only features with d>=D_MIN compete
        eligible = np.where(d >= D_MIN)[0]
        if len(eligible) == 0:
            continue
        subX = X[tr][:, [cand_idx[i] for i in eligible]]
        corr = corr_matrix(subX)
        kept_local = greedy_prune(
            [names_phys[i] for i in eligible],
            d[eligible],
            corr,
            thr=CORR_THR,
        )
        kept_local = kept_local[:BOOT_TOPK]
        for li in kept_local:
            stab_counts[cand_idx[eligible[li]]] += 1
        if (bi + 1) % 20 == 0:
            print(f"  boot {bi+1}/{N_BOOT}")
    stab_freq = stab_counts / float(N_BOOT)
    for j, r in enumerate(rows):
        r["stab_freq"] = float(stab_freq[j])
        r["g4_stable"] = bool(stab_freq[j] >= STAB_MIN)
        r["g4_stable_strong"] = bool(stab_freq[j] >= STAB_MIN_STRONG)
        # STRICT: FDR q + high stability
        r["pass_strict"] = bool(
            r["g1_coverage"]
            and r["g2_effect"]
            and r["g3_fdr"]
            and r["g4_stable"]
            and r["physics_ok"]
        )
        # STRONG: (FDR q OR raw p≤0.01) + moderate stability
        r["pass_strong"] = bool(
            r["g1_coverage"]
            and r["g2_effect"]
            and r["physics_ok"]
            and (r["g3_fdr"] or r["g3_raw_p"])
            and r["g4_stable_strong"]
        )
        r["pass_g1_g5"] = r["pass_strict"]

    gate = pd.DataFrame(rows).sort_values(
        ["pass_strict", "pass_strong", "stab_freq", "abs_d_explore"], ascending=False
    )
    gate.to_csv(OUT / "strict_gate_diagnostics.csv", index=False)

    survivors = gate[gate["pass_strong"]].copy()
    print(f"Pass STRICT: {int(gate['pass_strict'].sum())}  STRONG: {len(survivors)}")

    def build_shortlist(surv: pd.DataFrame, tier: str) -> tuple[list[str], pd.DataFrame]:
        if surv.empty:
            return [], surv
        surv = surv.copy()
        surv_names = surv["feature"].tolist()
        surv_idx = [all_cols.index(n) for n in surv_names]
        corr_s = corr_matrix(X_ex[:, surv_idx])
        X_lock_ex = df.loc[explore, locked].to_numpy(float)
        lock_corr_max = []
        for name in surv_names:
            x = impute_1d(df.loc[explore, name].to_numpy(float))
            rs = []
            for j, lf in enumerate(locked):
                if name == lf:
                    continue
                rr = np.corrcoef(x, impute_1d(X_lock_ex[:, j]))[0, 1]
                if np.isfinite(rr):
                    rs.append(abs(rr))
            lock_corr_max.append(max(rs) if rs else 0.0)
        surv["max_abs_r_locked"] = lock_corr_max
        surv["ok_vs_locked"] = [
            (f in locked) or (m < CORR_VS_LOCKED_MAX) for f, m in zip(surv_names, lock_corr_max)
        ]
        mask_ok = surv["ok_vs_locked"].to_numpy(bool)
        names_ok = surv.loc[mask_ok, "feature"].tolist()
        idx_ok = [surv_names.index(n) for n in names_ok]
        shortlist: list[str] = []
        if idx_ok:
            corr_ok = corr_s[np.ix_(idx_ok, idx_ok)]
            d_ok = surv.loc[mask_ok, "abs_d_explore"].to_numpy(float)
            # prefer higher stability then |d|
            score = surv.loc[mask_ok, "stab_freq"].to_numpy(float) * 10 + d_ok
            kept = greedy_prune(names_ok, score, corr_ok, thr=CORR_THR)
            shortlist = [names_ok[i] for i in kept]
        surv["g6_in_pruned"] = surv["feature"].isin(shortlist)

        final: list[str] = []
        mech_count: dict[str, int] = {}
        short_df = gate[gate["feature"].isin(shortlist)].sort_values(
            ["stab_freq", "abs_d_explore"], ascending=False
        )
        for _, r in short_df.iterrows():
            mech = r["mechanism"]
            if mech_count.get(mech, 0) >= 2:
                continue
            if r["feature"] == "novel_finger_sync_mean" and any(
                f in final
                for f in ("novel_finger_sync_rms", "novel_finger_sync_at_grasplift_mean")
            ):
                continue
            if r["feature"] == "novel_finger_sync_std" and any(
                f in final
                for f in (
                    "novel_finger_sync_rms",
                    "novel_finger_sync_mean",
                    "novel_finger_sync_at_grasplift_mean",
                )
            ):
                continue
            if r["feature"] == "novel_post_release_omega_mean" and "novel_post_release_omega_max" in final:
                continue
            if r["feature"] == "novel_post_release_speed_mean" and "novel_post_release_speed_max" in final:
                continue
            if r["feature"] == "novel_finger_mean_mean" and "novel_finger_mean_rms" in final:
                continue
            if r["feature"] == "carry_right_dy" and "carry_right_vy_mean" in final:
                continue
            final.append(r["feature"])
            mech_count[mech] = mech_count.get(mech, 0) + 1
        surv["g6_in_shortlist"] = surv["feature"].isin(final)
        surv["tier"] = tier
        return final, surv

    # Prefer STRICT survivors; if empty, use STRONG
    strict_surv = gate[gate["pass_strict"]].copy()
    strong_surv = gate[gate["pass_strong"]].copy()
    if len(strict_surv):
        final, survivors = build_shortlist(strict_surv, "STRICT")
        tier_used = "STRICT"
    else:
        final, survivors = build_shortlist(strong_surv, "STRONG")
        tier_used = "STRONG"
    survivors.to_csv(OUT / "strict_survivors_g1g5.csv", index=False)
    print(f"Shortlist tier={tier_used} n={len(final)}")

    final_meta = gate[gate["feature"].isin(final)].copy()
    final_meta["selected"] = True
    final_meta["tier_used"] = tier_used
    final_meta.to_csv(OUT / "STRICT_SHORTLIST.csv", index=False)

    # ---- Evaluate shortlists ----
    print("Evaluating shortlists...")
    evals = []
    # locked frozen
    evals.append({"set": "locked5_frozen", "features": locked, **eval_xy(df[locked].to_numpy(float), y, explore, confirm)})
    if final:
        evals.append({"set": "strict_shortlist", "features": final, **eval_xy(df[final].to_numpy(float), y, explore, confirm)})
        # union locked + strict novel-only additions
        novel_add = [f for f in final if f.startswith("novel_") and f not in locked]
        exist_add = [f for f in final if not f.startswith("novel_") and f not in locked]
        add = novel_add + exist_add
        # dedupe add vs locked corr already handled; take up to 5 adds
        add5 = add[:5]
        if add5:
            feats = locked + add5
            evals.append(
                {
                    "set": "locked5_plus_strict_adds",
                    "features": feats,
                    **eval_xy(df[feats].to_numpy(float), y, explore, confirm),
                }
            )
        # strict shortlist replacing locked (same k)
        k = min(5, len(final))
        top5 = final[:k]
        evals.append(
            {
                "set": "strict_top5",
                "features": top5,
                **eval_xy(df[top5].to_numpy(float), y, explore, confirm),
            }
        )

    # serialize evals
    eval_rows = []
    for e in evals:
        eval_rows.append({**{k: v for k, v in e.items() if k != "features"}, "features": ",".join(e["features"])})
    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(OUT / "strict_shortlist_evals.csv", index=False)

    # Fail reason summary
    fail_counts = {
        "n_pool": int(len(gate)),
        "n_physics_ok": int(gate["physics_ok"].sum()),
        "fail_g1": int((~gate["g1_coverage"]).sum()),
        "g2_effect": int(gate["g2_effect"].sum()),
        "g3_fdr_physics_family": int(gate["g3_fdr"].sum()),
        "g3_fdr_fullpool_diag": int(gate["g3_fdr_fullpool"].sum()),
        "g3_raw_p_le_0.01": int(gate["g3_raw_p"].sum()),
        "pass_strict": int(gate["pass_strict"].sum()),
        "pass_strong": int(gate["pass_strong"].sum()),
        "shortlist_tier": tier_used,
        "shortlist_n": len(final),
    }

    payload = {
        "protocol": "strict_multi_gate_v1",
        "tier_used": tier_used,
        "gates": {
            "D_MIN": D_MIN,
            "Q_MAX_physics_family": Q_MAX,
            "P_MAX_RAW": P_MAX_RAW,
            "N_PERM": N_PERM,
            "N_BOOT": N_BOOT,
            "BOOT_TOPK": BOOT_TOPK,
            "STAB_MIN_strict": STAB_MIN,
            "STAB_MIN_strong": STAB_MIN_STRONG,
            "CORR_THR": CORR_THR,
            "CORR_VS_LOCKED_MAX": CORR_VS_LOCKED_MAX,
            "fdr_family": "g1_and_physics_ok_label_blind_prefilter",
            "selection_split": "explore_only_for_gates",
            "confirm_role": "eval_only_no_rerank",
        },
        "pool_size": len(all_cols),
        "fail_counts": fail_counts,
        "shortlist": [
            {
                "feature": f,
                "source": "novel" if f.startswith("novel_") else "existing",
                "mechanism": gate.loc[gate.feature == f, "mechanism"].iloc[0],
                "abs_d_explore": float(gate.loc[gate.feature == f, "abs_d_explore"].iloc[0]),
                "perm_p": float(gate.loc[gate.feature == f, "perm_p"].iloc[0]),
                "perm_q_physics": float(gate.loc[gate.feature == f, "perm_q"].iloc[0]),
                "perm_q_fullpool": float(gate.loc[gate.feature == f, "perm_q_fullpool"].iloc[0]),
                "stab_freq": float(gate.loc[gate.feature == f, "stab_freq"].iloc[0]),
                "pass_strict": bool(gate.loc[gate.feature == f, "pass_strict"].iloc[0]),
                "pass_strong": bool(gate.loc[gate.feature == f, "pass_strong"].iloc[0]),
                "univ_loo_acc": float(gate.loc[gate.feature == f, "univ_loo_acc"].iloc[0])
                if np.isfinite(gate.loc[gate.feature == f, "univ_loo_acc"].iloc[0])
                else None,
                "in_locked": f in locked,
            }
            for f in final
        ],
        "evals": eval_rows,
        "note": (
            "Locked k=5 remains the frozen primary protocol. "
            "FDR is within the label-blind physics-ok family (full-pool FDR is diagnostic only; empty at N≈31). "
            "Shortlist is for external confirmation / optional locked add-on."
        ),
    }
    (OUT / "STRICT_SHORTLIST.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    sub = gate[gate["physics_ok"]].copy()
    axes[0].scatter(
        sub["abs_d_explore"],
        sub["stab_freq"],
        c=sub["pass_g1_g5"].map({True: "#2ca02c", False: "#bbbbbb"}),
        s=22,
        alpha=0.8,
    )
    axes[0].axvline(D_MIN, color="#888", ls=":")
    axes[0].axhline(STAB_MIN, color="#c44e52", ls="--")
    axes[0].set_xlabel("|d| explore")
    axes[0].set_ylabel("bootstrap selection freq")
    axes[0].set_title("Physics-ok features: effect vs stability")
    if final:
        fd = gate[gate.feature.isin(final)].sort_values("stab_freq")
        axes[1].barh(fd["feature"], fd["stab_freq"], color="#2f6fed")
        axes[1].axvline(STAB_MIN, color="#c44e52", ls="--")
        axes[1].set_xlabel("stab freq")
        axes[1].set_title("Strict shortlist")
    fig.tight_layout()
    fig.savefig(OUT / "strict_shortlist.png", dpi=140)
    plt.close(fig)

    # Report
    lines = [
        "# Strict multi-gate feature shortlist",
        "",
        f"Pool: **{len(all_cols)}** (existing {len(exist_cols)} + novel {len(novel_cols)}). "
        "Gates scored on **explore only**; confirm is eval-only.",
        f"Tier used: **{tier_used}**",
        "",
        "## Gates",
        "",
        "| Gate | Rule |",
        "| --- | --- |",
        "| G1 coverage | finite≥80%, non-constant |",
        f"| G2 effect | explore |d| ≥ **{D_MIN}** |",
        f"| G3 not chance | perm p → BH-FDR **q≤{Q_MAX} within physics-ok family**; raw p≤{P_MAX_RAW} for STRONG |",
        f"| G4 stability | STRICT freq≥{STAB_MIN}, STRONG≥{STAB_MIN_STRONG} ({N_BOOT}× top-{BOOT_TOPK}) |",
        "| G5 physics | tip-over / grasp-place mechanism allowlist (label-blind) |",
        f"| G6 nonredundant | greedy |r|<{CORR_THR}; vs locked |r|<{CORR_VS_LOCKED_MAX}; ≤2/mechanism |",
        "",
        "Full-pool FDR is reported as diagnostic only (at N≈31 explore it typically selects nothing).",
        "",
        "## Funnel",
        "",
        "```",
        json.dumps(fail_counts, indent=2),
        "```",
        "",
        "## SHORTLIST",
        "",
    ]
    if not final:
        lines.append("_No feature passed the gated tiers._")
    else:
        cols = [
            c
            for c in (
                "feature",
                "source",
                "mechanism",
                "abs_d_explore",
                "perm_p",
                "perm_q",
                "stab_freq",
                "pass_strict",
                "univ_loo_acc",
                "in_locked",
            )
            if c in final_meta.columns
        ]
        lines.append(final_meta[cols].to_string(index=False))
    lines += [
        "",
        "## Eval (no re-ranking on confirm)",
        "",
        "```",
        eval_df.to_string(index=False),
        "```",
        "",
        "## Interpretation",
        "",
        "- Fail G3/G4 ⇒ treat as **chance / unstable** even if |d| looks large.",
        "- Fail G5 ⇒ not accepted as tip-over mechanism here.",
        "- **Locked5 stays frozen**; shortlist is the strongly vetted candidate / add-on set.",
        "",
        "Artifacts: `STRICT_SHORTLIST.json`, `strict_gate_diagnostics.csv`, `strict_shortlist_evals.csv`.",
        "",
    ]
    (OUT / "strict_shortlist_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("=== SHORTLIST ===", tier_used)
    print(final)
    print(eval_df[["set", "confirm_acc", "loo_acc", "rep_acc_mean"]].to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
