#!/usr/bin/env python3
"""First-pass leakage-aware baseline on the 2nd (sim, right-hand) dataset.

Does NOT reuse Strict5 / locked features from the 1st real left-hand data.
Instead:
  1) rank combined features by explore-only |Cohen's d|
  2) freeze top-k on explore
  3) one-shot confirm Acc + LOO Acc + permutation p
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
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
OUT = ROOT / "ml" / "outputs" / "sim_right" / "baseline"
OUT.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
EXPLORE_FRAC = 0.65
TOP_K = 5
N_PERM = 500
# Duration/fraction features often proxy episode length; keep a physics-focused freeze too.
EXCLUDE_SUFFIXES = ("_frac", "_duration", "n_frames", "duration")
# Prefer cube-landing proxies when present (see build_cube_landing_features.py).
CUBE_PREFIX = "cube_"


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


def make_clf(C: float = 1.0) -> Pipeline:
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


def tune_C(X: np.ndarray, y: np.ndarray) -> float:
    best_c, best = 1.0, -1.0
    loo = LeaveOneOut()
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        preds = np.zeros(len(y), dtype=int)
        for tr, te in loo.split(X):
            clf = make_clf(C)
            clf.fit(X[tr], y[tr])
            preds[te] = clf.predict(X[te])
        acc = accuracy_score(y, preds)
        if acc > best:
            best, best_c = acc, C
    return best_c


def is_physicsish(name: str) -> bool:
    if name in EXCLUDE_SUFFIXES:
        return False
    return not any(name.endswith(suf) or name == suf.lstrip("_") for suf in EXCLUDE_SUFFIXES)


def eval_locked(
    X_all: np.ndarray,
    y: np.ndarray,
    episodes: np.ndarray,
    feat_cols: list[str],
    selected: list[str],
    explore_idx: np.ndarray,
    confirm_idx: np.ndarray,
    tag: str,
) -> dict:
    sel_idx = [feat_cols.index(f) for f in selected]
    X = X_all[:, sel_idx]
    Xe, ye = X[explore_idx], y[explore_idx]
    Xc, yc = X[confirm_idx], y[confirm_idx]

    C = tune_C(Xe, ye)
    clf = make_clf(C)
    clf.fit(Xe, ye)
    pred_c = clf.predict(Xc)
    confirm_acc = float(accuracy_score(yc, pred_c))
    confirm_f1 = float(f1_score(yc, pred_c, zero_division=0))

    rng = np.random.default_rng(RANDOM_STATE)
    boots = [accuracy_score(yc[b], pred_c[b]) for b in rng.integers(0, len(yc), (1000, len(yc)))]
    ci_lo, ci_hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))

    loo = LeaveOneOut()
    loo_pred = np.zeros(len(y), dtype=int)
    for tr, te in loo.split(X):
        c = make_clf(C)
        c.fit(X[tr], y[tr])
        loo_pred[te] = c.predict(X[te])
    loo_acc = float(accuracy_score(y, loo_pred))
    loo_f1 = float(f1_score(y, loo_pred, zero_division=0))

    null = []
    for _ in range(N_PERM):
        yp = rng.permutation(y)
        preds = np.zeros(len(y), dtype=int)
        for tr, te in loo.split(X):
            c = make_clf(C)
            c.fit(X[tr], yp[tr])
            preds[te] = c.predict(X[te])
        null.append(accuracy_score(yp, preds))
    null = np.asarray(null, float)
    perm_p = float((np.sum(null >= loo_acc) + 1) / (N_PERM + 1))
    majority = float(max(np.mean(y), 1 - np.mean(y)))

    locked = {
        "name": tag,
        "dataset": "2nd",
        "side": "right",
        "protocol": "explore_rank_freeze_v1",
        "features": selected,
        "n_features": len(selected),
    }
    (OUT / f"{tag}.json").write_text(json.dumps(locked, indent=2), encoding="utf-8")

    pred_df = pd.DataFrame(
        {
            "episode": episodes,
            "label": y,
            "pred_loo": loo_pred,
            "correct_loo": (loo_pred == y).astype(int),
        }
    )
    confirm_map = {int(episodes[i]): int(p) for i, p in zip(confirm_idx, pred_c)}
    pred_df["pred_confirm"] = pred_df["episode"].map(confirm_map)
    pred_df.to_csv(OUT / f"{tag}_predictions.csv", index=False)

    return {
        "tag": tag,
        "features": selected,
        "C": C,
        "confirm_acc": confirm_acc,
        "confirm_f1": confirm_f1,
        "confirm_acc_ci95": [ci_lo, ci_hi],
        "loo_acc": loo_acc,
        "loo_f1": loo_f1,
        "majority_baseline": majority,
        "confirm_lift_vs_majority": confirm_acc - majority,
        "permutation_p_loo": perm_p,
    }


def main() -> None:
    if not BANK.exists():
        raise FileNotFoundError(f"Missing {BANK}; run ml/build_sim_right_feature_bank.py first")

    df = pd.read_csv(BANK)
    y = df["label"].to_numpy(int)
    feat_cols = [c for c in df.columns if c not in ("episode", "label")]
    X_all = df[feat_cols].to_numpy(float)
    episodes = df["episode"].to_numpy(int)

    sss = StratifiedShuffleSplit(
        n_splits=1, test_size=1.0 - EXPLORE_FRAC, random_state=RANDOM_STATE
    )
    explore_idx, confirm_idx = next(sss.split(X_all, y))
    split_df = pd.DataFrame(
        {
            "episode": episodes,
            "label": y,
            "split": np.where(
                np.isin(np.arange(len(y)), explore_idx), "explore", "confirm"
            ),
        }
    )
    split_df.to_csv(OUT / "explore_confirm_split.csv", index=False)

    # Explore-only ranking
    rows = []
    for j, name in enumerate(feat_cols):
        d = cohens_d(X_all[explore_idx, j], y[explore_idx])
        finite = float(np.mean(np.isfinite(X_all[explore_idx, j])))
        rows.append({"feature": name, "abs_d": abs(d), "d": d, "finite_frac": finite})
    rank = pd.DataFrame(rows).sort_values("abs_d", ascending=False).reset_index(drop=True)
    rank.to_csv(OUT / "explore_feature_ranking.csv", index=False)

    cand = rank[(rank["finite_frac"] >= 0.8) & (rank["abs_d"] > 1e-6)].copy()
    selected_raw = cand.head(TOP_K)["feature"].tolist()
    if len(selected_raw) < TOP_K:
        selected_raw = rank.head(TOP_K)["feature"].tolist()

    cand_phys = cand[cand["feature"].map(is_physicsish)].copy()
    selected_phys = cand_phys.head(TOP_K)["feature"].tolist()
    if len(selected_phys) < TOP_K:
        selected_phys = rank[rank["feature"].map(is_physicsish)].head(TOP_K)["feature"].tolist()

    cand_cube = cand[cand["feature"].str.startswith(CUBE_PREFIX)].copy()
    selected_cube = cand_cube.head(TOP_K)["feature"].tolist()

    raw = eval_locked(
        X_all, y, episodes, feat_cols, selected_raw, explore_idx, confirm_idx, "LOCKED_SIMRIGHT_TOP5"
    )
    phys = eval_locked(
        X_all,
        y,
        episodes,
        feat_cols,
        selected_phys,
        explore_idx,
        confirm_idx,
        "LOCKED_SIMRIGHT_PHYSICS5",
    )
    cube = None
    if len(selected_cube) >= 3:
        cube = eval_locked(
            X_all,
            y,
            episodes,
            feat_cols,
            selected_cube,
            explore_idx,
            confirm_idx,
            "LOCKED_SIMRIGHT_CUBE5",
        )

    # Prefer cube-landing freeze when available; else physics.
    primary = cube if cube is not None else phys
    primary_tag = "LOCKED_SIMRIGHT_CUBE5" if cube is not None else "LOCKED_SIMRIGHT_PHYSICS5"
    (OUT / "LOCKED_SIMRIGHT_FEATURES.json").write_text(
        json.dumps(
            {
                **json.loads((OUT / f"{primary_tag}.json").read_text(encoding="utf-8")),
                "note": (
                    "Primary = cube-landing proxies when present "
                    "(upright/tip/ω/release impact). No full retreat phase."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "n": int(len(y)),
        "n_explore": int(len(explore_idx)),
        "n_confirm": int(len(confirm_idx)),
        "primary": primary,
        "raw_top5": raw,
        "physics_top5": phys,
        "cube_top5": cube,
        "top10_explore": cand.head(10)[["feature", "d", "abs_d"]].to_dict(orient="records"),
        "top10_explore_physics": cand_phys.head(10)[["feature", "d", "abs_d"]].to_dict(
            orient="records"
        ),
        "top10_explore_cube": cand_cube.head(10)[["feature", "d", "abs_d"]].to_dict(
            orient="records"
        ),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.read_csv(OUT / f"{primary_tag}_predictions.csv").assign(split=split_df["split"]).to_csv(
        OUT / "predictions.csv", index=False
    )

    top = cand.head(15)
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#54A24B" if d > 0 else "#E45756" for d in top["d"]]
    ax.barh(top["feature"][::-1], top["abs_d"][::-1], color=colors[::-1])
    ax.set_xlabel("|Cohen's d| (explore only)")
    ax.set_title("Sim-right 2nd data — top explore effects")
    fig.tight_layout()
    fig.savefig(OUT / "explore_top_effects.png", dpi=140)
    plt.close(fig)

    def _blk(name: str, res: dict) -> str:
        lo, hi = res["confirm_acc_ci95"]
        return "\n".join(
            [
                f"### {name}",
                "",
                "```",
                "\n".join(res["features"]),
                "```",
                "",
                f"- Confirm Acc: **{res['confirm_acc']:.3f}** [{lo:.3f}, {hi:.3f}]",
                f"- Confirm F1: {res['confirm_f1']:.3f}",
                f"- LOO Acc: {res['loo_acc']:.3f}",
                f"- Permutation p: {res['permutation_p_loo']:.4f}",
                f"- Lift vs majority: {res['confirm_lift_vs_majority']:+.3f}",
            ]
        )

    cube_blk = _blk("Primary — cube-landing top-5", cube) if cube is not None else "_no cube_ features in bank_"
    report = f"""# Sim-right (2nd dataset) baseline

Simulation / **right-hand** cube drop. Task label ≈ whether the cube landed on its **bottom face**.
Motion: approach(→right) → descend → grasp → lift → carry_left → place (release).
Post-release hand frames are not a retreat phase; cube_* uses a short release_tail window only.

CSV has **no cube pose** — upright landing is inferred from palm tip/ω + release impact
(rigid-grasp proxy). See `cube_landing_features.csv`.

## Protocol

- Explore/confirm stratified split ({EXPLORE_FRAC:.0%}/{1 - EXPLORE_FRAC:.0%}), seed={RANDOM_STATE}
- Rank features on **explore only** by |Cohen's d|
- Freeze top-{TOP_K} (cube / physics / raw), tune LogReg `C` on explore LOO
- Primary = cube-landing freeze when available

## Results

N={len(y)} (success {int(y.sum())} / fail {int(len(y) - y.sum())}), majority={primary['majority_baseline']:.3f}

{cube_blk}

{_blk("Comparison — physics top-5", phys)}

{_blk("Comparison — raw top-5", raw)}

## Why not Strict5?

Strict5 targets real left-hand tumbler pick-and-place. This bank targets sim cube upright landing.

## Artifacts

- `LOCKED_SIMRIGHT_FEATURES.json` (primary)
- `LOCKED_SIMRIGHT_CUBE5.json` / `LOCKED_SIMRIGHT_PHYSICS5.json` / `LOCKED_SIMRIGHT_TOP5.json`
- `../cube_landing_features.csv`
- `explore_feature_ranking.csv`, `summary.json`, `predictions.csv`
"""
    (OUT / "SIMRIGHT_BASELINE_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
