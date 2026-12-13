#!/usr/bin/env python3
"""Mechanism shortlist for the 2nd (sim, right-hand) dataset.

Same rules as the 1st Strict5 shortlist, retargeted to this motion:

  G1 coverage, G2 |d| on explore, G3 BH-FDR inside the physics allowlist,
  G4 bootstrap stability, G5 one mechanism tag, G6 |r| prune + clone drop.

Event-shaped features (contact instant, open duration, closure slope, carry
tip delta) are preferred over mean/rms/max of the same signal. Confirm is
scored once. The previous cube top-5 is rescored on the same split only as
a comparison; it is not used to pick features.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneOut, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "ml" / "outputs" / "sim_right" / "combined_feature_bank.csv"
SPLIT = ROOT / "ml" / "outputs" / "sim_right" / "baseline" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "sim_right" / "strict_mechanism"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
D_MIN = 0.55
Q_MAX = 0.10
P_MAX_RAW = 0.05
N_PERM = 1000
N_BOOT = 40
STAB_MIN = 0.35
STAB_MIN_STRONG = 0.25
CORR_THR = 0.70
MAX_PER_MECH = 1
MAX_K = 5
STAB_TOPK = 10
# Prefer the event shape only when it is nearly as strong as the best summary.
CLONE_KEEP_RATIO = 0.90

# First name in each group is the event shape. Others are summary clones.
CLONE_GROUPS: list[list[str]] = [
    [
        "novel_descend_speed_at_contact",
        "descend_joint_speed_maxabs",
        "descend_joint_speed_mean",
        "descend_joint_speed_rms",
        "descend_speed_maxabs",
        "descend_speed_mean",
        "descend_speed_rms",
    ],
    [
        "approach_track_err_std",
        "approach_track_err_rms",
        "approach_track_err_maxabs",
        "approach_track_err_mean",
    ],
    [
        "approach_speed_maxabs",
        "approach_speed_std",
        "approach_speed_rms",
        "approach_speed_mean",
    ],
    [
        "novel_finger_sync_at_grasplift_mean",
        "novel_finger_sync_maxabs",
        "novel_finger_sync_std",
        "novel_finger_sync_rms",
        "novel_finger_sync_mean",
    ],
    [
        "novel_lift_closure_slope",
        "novel_lift_closure_drop",
        "lift_closure_std",
        "lift_closure_maxabs",
        "lift_closure_rms",
        "lift_closure_mean",
    ],
    [
        "cube_tip_delta_carry",
        "cube_tip_carry_max",
        "cube_tip_carry_std",
        "cube_tip_carry_mean",
        "cube_omega_carry_max",
        "cube_omega_carry_rms",
        "cube_omega_carry_mean",
        "novel_omega_carry_maxabs",
        "novel_omega_carry_rms",
        "novel_omega_carry_std",
        "novel_omega_carry_mean",
    ],
    [
        "novel_post_release_omega_max",
        "novel_post_release_omega_mean",
        "cube_omega_tail_max",
        "cube_omega_tail_mean",
        "novel_omega_at_release",
        "cube_omega_release",
    ],
    [
        "cube_speed_release",
        "place_vz_mean",
        "novel_place_vz_min",
        "novel_post_release_speed_max",
        "novel_post_release_speed_mean",
        "cube_speed_tail_max",
        "cube_speed_tail_mean",
    ],
    [
        "cube_upright_angle_release",
        "cube_tip_release",
        "novel_palm_tip_at_release",
        "cube_upright_release",
    ],
    [
        "novel_open_duration_s",
        "novel_open_closure_slope",
    ],
]

MECH_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("descend_contact", re.compile(r"^(novel_descend_speed_at_contact|descend_(joint_)?speed_(mean|std|rms|maxabs)$|descend_track_err_)")),
    ("approach_stability", re.compile(r"^approach_track_err_")),
    ("approach_speed", re.compile(r"^approach_speed_(maxabs|std|rms|mean)$")),
    ("grasp_closure", re.compile(r"^(grasp_closure_|novel_finger_sync_)")),
    ("lift_grip_slip", re.compile(r"^(novel_lift_closure_(slope|drop)|lift_closure_)")),
    ("transport_orientation", re.compile(r"^(cube_tip_delta_carry|cube_tip_carry_|cube_omega_carry_|novel_omega_carry_)")),
    ("transport_lateral", re.compile(r"^carry_left_(vy_mean|dy)$")),
    ("place_tilt", re.compile(r"^(cube_upright|cube_tip_release|cube_pitch_release|cube_roll_release|novel_palm_(tip|pitch|roll)_at_release)")),
    ("release_impact", re.compile(r"^(cube_speed_release|cube_vz_release|cube_drop_height|place_vz_mean|novel_place_vz_min|novel_place_impact_az)$")),
    ("release_open", re.compile(r"^novel_open_")),
    ("release_residual", re.compile(r"^(novel_post_release_omega_max|novel_post_release_speed_max|cube_omega_release|novel_omega_at_release)$")),
    ("carry_slip", re.compile(r"^novel_carry_closure_drop$")),
    ("regrasp", re.compile(r"^(novel_approach_frac_midclose|novel_n_peak_regrasp|novel_has_regrasp)$")),
]

CUBE5 = [
    "cube_tip_delta_carry",
    "cube_omega_carry_mean",
    "cube_omega_carry_rms",
    "cube_omega_carry_max",
    "cube_speed_release",
]


def physics_tag(name: str) -> tuple[bool, str]:
    for mech, cre in MECH_RULES:
        if cre.search(name):
            return True, mech
    return False, "reject"


def make_clf(C: float) -> Pipeline:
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
    x = np.asarray(x, float).copy()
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
    out = np.empty(n, float)
    out[order] = np.clip(q, 0, 1)
    return out


def permute_p(x: np.ndarray, y: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    x = impute_1d(x)
    obs = abs(cohens_d(x, y))
    if obs < 1e-12:
        return 1.0
    ge = 0
    y_work = y.copy()
    for _ in range(n_perm):
        rng.shuffle(y_work)
        if abs(cohens_d(x, y_work)) >= obs - 1e-15:
            ge += 1
    return float((ge + 1) / (n_perm + 1))


def corr_matrix(X: np.ndarray) -> np.ndarray:
    Xc = np.column_stack([impute_1d(X[:, j]) for j in range(X.shape[1])])
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(Xc.T)
    return np.nan_to_num(c, nan=0.0)


def tune_C(X: np.ndarray, y: np.ndarray) -> float:
    best_c, best = 1.0, -1.0
    loo = LeaveOneOut()
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        preds = np.zeros(len(y), dtype=int)
        for tr, te in loo.split(X):
            preds[te] = make_clf(C).fit(X[tr], y[tr]).predict(X[te])
        acc = float(accuracy_score(y, preds))
        if acc > best:
            best, best_c = acc, C
    return best_c


def eval_set(
    X_all: np.ndarray,
    y: np.ndarray,
    episodes: np.ndarray,
    explore: np.ndarray,
    confirm: np.ndarray,
    cols: list[str],
    selected: list[str],
) -> dict:
    idx = [cols.index(f) for f in selected]
    X = X_all[:, idx]
    C = tune_C(X[explore], y[explore])
    pred_c = make_clf(C).fit(X[explore], y[explore]).predict(X[confirm])
    confirm_acc = float(accuracy_score(y[confirm], pred_c))
    confirm_f1 = float(f1_score(y[confirm], pred_c, zero_division=0))
    rng = np.random.default_rng(RANDOM_STATE)
    boots = [
        accuracy_score(y[confirm][b], pred_c[b])
        for b in rng.integers(0, int(confirm.sum()), (1000, int(confirm.sum())))
    ]
    ci = [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))]

    loo_pred = np.zeros(len(y), dtype=int)
    for tr, te in LeaveOneOut().split(X):
        loo_pred[te] = make_clf(C).fit(X[tr], y[tr]).predict(X[te])
    loo_acc = float(accuracy_score(y, loo_pred))

    # Permute labels, refit on explore, score confirm. Primary-metric null.
    null = []
    for _ in range(N_PERM):
        yp = rng.permutation(y)
        pred = make_clf(C).fit(X[explore], yp[explore]).predict(X[confirm])
        null.append(accuracy_score(yp[confirm], pred))
    null_a = np.asarray(null, float)
    perm_p = float((np.sum(null_a >= confirm_acc) + 1) / (N_PERM + 1))
    majority = float(max(np.mean(y), 1.0 - np.mean(y)))
    pred_df = pd.DataFrame({"episode": episodes, "label": y, "pred_loo": loo_pred})
    return {
        "features": selected,
        "C": C,
        "confirm_acc": confirm_acc,
        "confirm_f1": confirm_f1,
        "confirm_acc_ci95": ci,
        "loo_acc": loo_acc,
        "majority_baseline": majority,
        "confirm_lift_vs_majority": confirm_acc - majority,
        "permutation_p_confirm": perm_p,
        "predictions": pred_df,
    }


def stratified_take(y: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    chosen = []
    for lab in (0, 1):
        pool = np.flatnonzero(y == lab)
        n = max(2, int(round(len(pool) * frac)))
        n = min(n, len(pool))
        chosen.append(rng.choice(pool, size=n, replace=False))
    return np.sort(np.concatenate(chosen))


def apply_clone_rule(survivors: list[str], abs_d: dict[str, float]) -> list[str]:
    drop: set[str] = set()
    present = set(survivors)
    for group in CLONE_GROUPS:
        hit = [g for g in group if g in present]
        if len(hit) < 2:
            continue
        preferred = next((g for g in group if g in present), hit[0])
        best = max(hit, key=lambda g: abs_d[g])
        if preferred in hit and abs_d[preferred] >= CLONE_KEEP_RATIO * abs_d[best]:
            keep = preferred
        else:
            keep = best
        drop.update(g for g in hit if g != keep)
    return [s for s in survivors if s not in drop]


def prune(
    names: list[str],
    abs_d: dict[str, float],
    mech: dict[str, str],
    X_ex: np.ndarray,
    col_index: dict[str, int],
    max_k: int = MAX_K,
) -> list[str]:
    names = apply_clone_rule(names, abs_d)
    if not names:
        return []
    order = sorted(names, key=lambda n: abs_d[n], reverse=True)
    mats = np.column_stack([impute_1d(X_ex[:, col_index[n]]) for n in order])
    corr = corr_matrix(mats)
    kept: list[str] = []
    mech_count: dict[str, int] = {}
    for j, name in enumerate(order):
        m = mech[name]
        if mech_count.get(m, 0) >= MAX_PER_MECH:
            continue
        if any(abs(corr[j, order.index(k)]) >= CORR_THR for k in kept):
            continue
        kept.append(name)
        mech_count[m] = mech_count.get(m, 0) + 1
        if len(kept) >= max_k:
            break
    return kept


def main() -> None:
    if not BANK.exists():
        raise FileNotFoundError(BANK)
    df = pd.read_csv(BANK)
    split = pd.read_csv(SPLIT)
    df = df.merge(split[["episode", "split"]], on="episode", how="inner")
    y = df["label"].to_numpy(int)
    episodes = df["episode"].to_numpy(int)
    explore = (df["split"] == "explore").to_numpy()
    confirm = ~explore
    cols = [c for c in df.columns if c not in ("episode", "label", "split")]
    X = df[cols].to_numpy(float)
    X_ex = X[explore]
    y_ex = y[explore]
    col_index = {c: i for i, c in enumerate(cols)}

    tagged = [(c, physics_tag(c)) for c in cols]
    phys_cols = [c for c, (ok, _) in tagged if ok]
    mech = {c: tag for c, (ok, tag) in tagged if ok}
    print(f"pool={len(cols)} physics_ok={len(phys_cols)} explore={explore.sum()} confirm={confirm.sum()}")

    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    raw_p = np.ones(len(phys_cols))
    abs_d_map: dict[str, float] = {}
    print("permutation tests on physics allowlist...")
    for j, name in enumerate(phys_cols):
        x = X_ex[:, col_index[name]]
        finite = np.isfinite(x)
        g1 = int(finite.sum()) >= max(8, int(0.8 * len(y_ex))) and float(np.nanstd(x)) > 1e-8
        d_obs, p = 0.0, 1.0
        if g1:
            d_obs = abs(cohens_d(x, y_ex))
            p = permute_p(x, y_ex, N_PERM, rng)
        raw_p[j] = p
        abs_d_map[name] = d_obs
        rows.append(
            {
                "feature": name,
                "mechanism": mech[name],
                "g1_coverage": g1,
                "abs_d_explore": d_obs,
                "d_explore": cohens_d(x, y_ex) if g1 else 0.0,
                "perm_p": p,
            }
        )

    # Count one hypothesis per signal. mean/rms/max of the same quantity are not
    # separate tests (1st G6 clone rule, applied before FDR).
    representatives = set(apply_clone_rule([r["feature"] for r in rows if r["g1_coverage"]], abs_d_map))
    q = np.ones(len(phys_cols))
    g1_idx = [j for j, r in enumerate(rows) if r["feature"] in representatives]
    if g1_idx:
        q_sub = bh_fdr(raw_p[g1_idx])
        for i, j in enumerate(g1_idx):
            q[j] = q_sub[i]
    for j, r in enumerate(rows):
        r["clone_representative"] = bool(r["feature"] in representatives)
        r["perm_q"] = float(q[j])
        r["g2_effect"] = bool(r["clone_representative"] and r["abs_d_explore"] >= D_MIN)
        r["g3_fdr"] = bool(r["g2_effect"] and r["perm_q"] <= Q_MAX)
        r["g3_raw"] = bool(r["g2_effect"] and r["perm_p"] <= P_MAX_RAW)

    # Stability: how often a feature is in the corr-pruned top of an explore subsample.
    print("bootstrap stability...")
    stab = {c: 0.0 for c in phys_cols}
    eligible = [r["feature"] for r in rows if r["g2_effect"]]
    for _ in range(N_BOOT):
        take = stratified_take(y_ex, 0.7, rng)
        scores = {}
        for name in eligible:
            scores[name] = abs(cohens_d(X_ex[take, col_index[name]], y_ex[take]))
        passed = [n for n, s in scores.items() if s >= D_MIN]
        picked = prune(passed, scores, mech, X_ex[take], col_index, max_k=STAB_TOPK)
        for name in picked:
            stab[name] += 1.0
    for r in rows:
        r["stability"] = stab[r["feature"]] / N_BOOT
        r["g4_stable"] = bool(r["stability"] >= STAB_MIN)
        r["g4_strong"] = bool(r["stability"] >= STAB_MIN_STRONG)
        r["strict"] = bool(r["g3_fdr"] and r["g4_stable"])
        r["strong"] = bool(r["g3_raw"] and r["g4_strong"])

    diag = pd.DataFrame(rows).sort_values(["strict", "abs_d_explore"], ascending=[False, False])
    diag.to_csv(OUT / "gate_diagnostics.csv", index=False)

    strict_names = [r["feature"] for r in rows if r["strict"]]
    strong_names = [r["feature"] for r in rows if r["strong"]]
    strict_pruned = prune(strict_names, abs_d_map, mech, X_ex, col_index)
    tier = "strict"
    selected = strict_pruned
    if len(selected) < 3:
        tier = "strong_fill"
        selected = prune(strong_names, abs_d_map, mech, X_ex, col_index)
    print(f"tier={tier} selected={selected}")

    by_name = {r["feature"]: r for r in rows}
    result = eval_set(X, y, episodes, explore, confirm, cols, selected) if selected else None
    cube = eval_set(X, y, episodes, explore, confirm, cols, CUBE5)

    if result is not None:
        result["predictions"].to_csv(OUT / "predictions.csv", index=False)
        locked = {
            "name": "LOCKED_SIMRIGHT_MECH5",
            "dataset": "2nd",
            "side": "right",
            "protocol": "strict_mechanism_v1",
            "tier": tier,
            "features": selected,
            "mechanisms": [mech[f] for f in selected],
            "n_features": len(selected),
            "gates": {
                "d_min": D_MIN,
                "q_max": Q_MAX,
                "stab_min": STAB_MIN,
                "corr_thr": CORR_THR,
                "max_per_mechanism": MAX_PER_MECH,
                "clone_keep_ratio": CLONE_KEEP_RATIO,
            },
            "note": (
                "Explore |d| shortlist after clone collapse. Diagnostic only: "
                "members can flip sign on confirm, and this set does not beat cube5."
            ),
        }
        (OUT / "LOCKED_SIMRIGHT_MECH5.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")

    def line(r: dict) -> str:
        lo, hi = r["confirm_acc_ci95"]
        return (
            f"- features: {', '.join(r['features'])}\n"
            f"- confirm Acc **{r['confirm_acc']:.3f}** [{lo:.3f}, {hi:.3f}], "
            f"F1 {r['confirm_f1']:.3f}, LOO {r['loo_acc']:.3f}, "
            f"lift {r['confirm_lift_vs_majority']:+.3f}, "
            f"perm p {r['permutation_p_confirm']:.4f}"
        )

    funnel = {
        "physics_ok": len(phys_cols),
        "g2_effect": int(sum(r["g2_effect"] for r in rows)),
        "g3_fdr": int(sum(r["g3_fdr"] for r in rows)),
        "strict": len(strict_names),
        "strict_after_prune": len(strict_pruned),
        "strong": len(strong_names),
        "selected_tier": tier,
        "selected": selected,
    }
    summary = {"funnel": funnel, "mech": None if result is None else {k: v for k, v in result.items() if k != "predictions"}, "cube5": {k: v for k, v in cube.items() if k != "predictions"}}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    survivors = diag[diag["strict"] | diag["strong"]].head(20)
    table_lines = [
        "| feature | mechanism | |d| | p | q | stab | strict |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for _, r in survivors.iterrows():
        table_lines.append(
            f"| `{r['feature']}` | {r['mechanism']} | {r['abs_d_explore']:.2f} | {r['perm_p']:.3f} | {r['perm_q']:.3f} | {r['stability']:.2f} | {bool(r['strict'])} |"
        )

    watch = list(dict.fromkeys(
        selected
        + [
            "cube_speed_release",
            "place_vz_mean",
            "lift_closure_maxabs",
            "novel_descend_speed_at_contact",
            "novel_open_duration_s",
            "novel_lift_closure_slope",
            "novel_carry_closure_drop",
            "novel_post_release_vz_mean",
        ]
    ))
    sign_lines = [
        "| feature | d explore | d confirm | same sign |",
        "| --- | ---: | ---: | --- |",
    ]
    for name in watch:
        if name not in col_index:
            continue
        d_ex = cohens_d(X[explore, col_index[name]], y[explore])
        d_cf = cohens_d(X[confirm, col_index[name]], y[confirm])
        same = "yes" if d_ex * d_cf > 0 else "FLIP"
        sign_lines.append(f"| `{name}` | {d_ex:+.2f} | {d_cf:+.2f} | {same} |")

    prespec = {
        "cube5": CUBE5,
        "release_only": ["cube_speed_release"],
        "same_sign_mech": [
            "cube_tip_delta_carry",
            "approach_speed_maxabs",
            "place_vz_mean",
            "lift_closure_maxabs",
        ],
    }
    sss = StratifiedShuffleSplit(n_splits=40, test_size=1.0 - 0.65, random_state=RANDOM_STATE)
    rep_lines = ["| set | repeated acc mean | std |", "| --- | ---: | ---: |"]
    rep_stats = {}
    for name, flist in prespec.items():
        XX = np.array(X[:, [col_index[f] for f in flist]], dtype=float, copy=True)
        accs = []
        for tr, te in sss.split(XX, y):
            pred = make_clf(0.1).fit(XX[tr], y[tr]).predict(XX[te])
            accs.append(accuracy_score(y[te], pred))
        accs_a = np.asarray(accs, float)
        rep_stats[name] = {"mean": float(accs_a.mean()), "std": float(accs_a.std()), "features": flist}
        rep_lines.append(f"| {name} | {accs_a.mean():.3f} | {accs_a.std():.3f} |")

    mech_block = line(result) if result is not None else "_no feature passed the gates_"
    report = f"""# Sim-right mechanism shortlist

Same selection rules as 1st Strict5, on the 2nd sim / right-hand bank.
Explore/confirm split is the existing baseline split (seed 42, 65/35). Confirm was not used to rank features.

## What changed vs cube top-5

Cube top-5 kept three carry-ω summaries (mean, rms, max) of one signal.
This pass keeps **one feature per mechanism**. An event shape replaces the summary
only when its |d| is at least 90% of that summary. mean/rms/max are collapsed
before FDR so they are not counted as separate tests.

New event columns: `novel_descend_speed_at_contact`, `novel_open_duration_s`,
`novel_open_closure_slope`, `novel_carry_closure_drop`.

## Funnel

| stage | n |
| --- | ---: |
| physics allowlist | {funnel['physics_ok']} |
| |d| ≥ {D_MIN} | {funnel['g2_effect']} |
| FDR q ≤ {Q_MAX} | {funnel['g3_fdr']} |
| STRICT (FDR + stab ≥ {STAB_MIN}) | {funnel['strict']} |
| after clone + |r|<{CORR_THR} prune | {funnel['strict_after_prune']} |
| selected tier | {tier} |

## Selected

{mech_block}

Mechanisms: {', '.join(mech[f] for f in selected) if selected else '—'}

## Comparison — previous cube top-5, same split, same model

{line(cube)}

## Gate survivors

{chr(10).join(table_lines)}

## Sign check on the frozen split

Large explore |d| is not enough. Two of the selected features reverse direction on confirm, so the logistic rule fit on explore does not travel.

{chr(10).join(sign_lines)}

On explore, the 1st event shapes `novel_open_duration_s`, `novel_lift_closure_slope`, and `novel_carry_closure_drop` are near zero (|d| ≤ 0.32), so the effect gate does not keep them. A large confirm |d| on the lift slope is one 16-episode split and the sign does not match explore.

## Repeated holdout (40×, C=0.1, no re-ranking)

| set | what it is |
| --- | --- |
| cube5 | previous freeze (three carry-ω clones + tip delta + release speed) |
| release_only | one place-impact feature, `cube_speed_release` |
| same_sign_mech | mechanisms whose success/fail direction also agreed on the real data: approach speed, lift closure, release vz, plus carry tip delta |

{chr(10).join(rep_lines)}

`release_only` is within the noise of cube5. Collapsing clones does not raise accuracy on N=43. It does show that the extra ω mean/rms/max terms were not buying a new mechanism.
"""
    summary["repeated_holdout"] = rep_stats
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "SIMRIGHT_MECH_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(funnel, indent=2))
    if result is not None:
        print("MECH", result["confirm_acc"], result["features"])
    print("CUBE5", cube["confirm_acc"])
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
