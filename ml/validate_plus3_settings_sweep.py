#!/usr/bin/env python3
"""Settings-sensitivity validation for locked5+strict3 (plus3).

Sweeps protocol/model/preprocessing/split/threshold settings without new data
or feature reselection. Compares against locked5 under the same setting when
applicable.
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
from sklearn.model_selection import LeaveOneOut, StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
NOVEL = ROOT / "ml" / "outputs" / "novel_physics_features" / "novel_physics_features.csv"
PLUS = ROOT / "ml" / "frozen_protocol" / "LOCKED_PLUS_STRICT3.json"
SPLIT = ROOT / "ml" / "outputs" / "leakage_safe_protocol" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "plus3_settings_sweep"
OUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42


def load_data():
    plus = json.loads(PLUS.read_text(encoding="utf-8"))
    cache = pd.read_csv(CACHE)
    existing = cache[cache["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    novel = pd.read_csv(NOVEL)
    split = pd.read_csv(SPLIT)
    df = existing.merge(novel.drop(columns=["label"]), on="episode", how="inner")
    df = df.merge(split[["episode", "split"]], on="episode", how="inner")
    y = df["label"].to_numpy(int)
    explore = (df["split"] == "explore").to_numpy()
    confirm = ~explore
    X5 = df[plus["base_features"]].to_numpy(float)
    X8 = df[plus["features"]].to_numpy(float)
    return df, y, explore, confirm, X5, X8, plus


def make_pipe(
    C=1.0,
    penalty="l2",
    class_weight="balanced",
    solver="lbfgs",
    scaler="standard",
    impute="median",
    max_iter=5000,
    l1_ratio=None,
):
    if impute == "median":
        imp = SimpleImputer(strategy="median")
    elif impute == "mean":
        imp = SimpleImputer(strategy="mean")
    elif impute == "most_frequent":
        imp = SimpleImputer(strategy="most_frequent")
    else:
        raise ValueError(impute)

    if scaler == "standard":
        sc = StandardScaler()
    elif scaler == "robust":
        sc = RobustScaler()
    elif scaler == "minmax":
        sc = MinMaxScaler()
    elif scaler == "none":
        sc = "passthrough"
    else:
        raise ValueError(scaler)

    kw = dict(
        C=C,
        penalty=penalty,
        class_weight=None if class_weight == "none" else class_weight,
        solver=solver,
        max_iter=max_iter,
        random_state=RANDOM_STATE,
    )
    if penalty == "elasticnet":
        kw["l1_ratio"] = 0.5 if l1_ratio is None else l1_ratio
        kw["solver"] = "saga"
    if penalty == "l1":
        kw["solver"] = "liblinear" if solver == "lbfgs" else solver

    clf = LogisticRegression(**kw)
    steps = [("imp", imp)]
    if sc != "passthrough":
        steps.append(("sc", sc))
    steps.append(("clf", clf))
    return Pipeline(steps)


def predict_with_threshold(model, X, thr=0.5):
    if hasattr(model, "predict_proba"):
        prob = model.predict_proba(X)[:, 1]
        pred = (prob >= thr).astype(int)
        return pred, prob
    pred = model.predict(X)
    return pred, None


def tune_C(X, y, grid, pipe_factory, n_splits=4):
    n_splits = max(2, min(n_splits, int(np.min(np.bincount(y)))))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    best_C, best = grid[0], -1.0
    for C in grid:
        accs = []
        for tr, te in cv.split(X, y):
            m = pipe_factory(C)
            m.fit(X[tr], y[tr])
            accs.append(accuracy_score(y[te], m.predict(X[te])))
        mean = float(np.mean(accs))
        if mean > best:
            best, best_C = mean, C
    return best_C, best


def eval_confirm(model, X, y, explore, confirm, thr=0.5):
    model.fit(X[explore], y[explore])
    pred, prob = predict_with_threshold(model, X[confirm], thr=thr)
    out = {
        "confirm_acc": float(accuracy_score(y[confirm], pred)),
        "confirm_f1": float(f1_score(y[confirm], pred, zero_division=0)),
    }
    if prob is not None and len(np.unique(y[confirm])) > 1:
        out["confirm_auc"] = float(roc_auc_score(y[confirm], prob))
    return out


def loo_acc(pipe_factory, X, y, C=None):
    pred = np.zeros(len(y), int)
    for tr, te in LeaveOneOut().split(X):
        Cc = C if C is not None else 1.0
        m = pipe_factory(Cc)
        m.fit(X[tr], y[tr])
        pred[te] = m.predict(X[te])
    return float(accuracy_score(y, pred))


def repeated_acc(pipe_factory, X, y, C=None, n=25, train_size=0.65, seed=RANDOM_STATE):
    sss = StratifiedShuffleSplit(n_splits=n, train_size=train_size, random_state=seed)
    accs = []
    for tr, te in sss.split(X, y):
        Cc = C
        if Cc is None:
            # fixed C=1 inside factory
            m = pipe_factory(1.0)
        else:
            m = pipe_factory(Cc)
        m.fit(X[tr], y[tr])
        accs.append(accuracy_score(y[te], m.predict(X[te])))
    accs = np.asarray(accs, float)
    return float(accs.mean()), float(accs.std()), accs


def main() -> None:
    df, y, explore, confirm, X5, X8, plus = load_data()
    sets = {"locked5": X5, "plus3": X8}
    rows = []

    # ---------- 1) C grid (fixed settings) ----------
    print("1) C grid...")
    for C in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
        for sname, X in sets.items():
            pipe = make_pipe(C=C)
            ev = eval_confirm(pipe, X, y, explore, confirm)
            la = loo_acc(lambda c, C=C: make_pipe(C=C), X, y, C=C)
            rm, rs, _ = repeated_acc(lambda c, C=C: make_pipe(C=C), X, y, C=C, n=20)
            rows.append(
                {
                    "axis": "C",
                    "setting": f"C={C}",
                    "feature_set": sname,
                    **ev,
                    "loo_acc": la,
                    "rep_acc_mean": rm,
                    "rep_acc_std": rs,
                    "C": C,
                }
            )
            print(f"  C={C} {sname}: confirm={ev['confirm_acc']:.3f} loo={la:.3f} rep={rm:.3f}")

    # ---------- 2) C-tuning grids / inner CV folds ----------
    print("2) C-tune protocols...")
    grids = {
        "grid_coarse": [0.1, 1.0, 10.0],
        "grid_default": [0.1, 0.3, 1.0, 3.0, 10.0],
        "grid_fine": [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0],
        "grid_wide": [0.01, 0.1, 1.0, 10.0, 100.0],
    }
    for gname, grid in grids.items():
        for n_splits in (3, 4, 5):
            if np.min(np.bincount(y[explore])) < n_splits:
                continue
            for sname, X in sets.items():
                factory = lambda C: make_pipe(C=C)
                Cstar, inner = tune_C(X[explore], y[explore], grid, factory, n_splits=n_splits)
                pipe = make_pipe(C=Cstar)
                ev = eval_confirm(pipe, X, y, explore, confirm)
                la = loo_acc(lambda c, C=Cstar: make_pipe(C=C), X, y, C=Cstar)
                rows.append(
                    {
                        "axis": "C_tune",
                        "setting": f"{gname}_inner{n_splits}",
                        "feature_set": sname,
                        **ev,
                        "loo_acc": la,
                        "C": Cstar,
                        "inner_cv_acc": inner,
                        "n_inner_splits": n_splits,
                        "grid": gname,
                    }
                )

    # ---------- 3) class_weight ----------
    print("3) class_weight...")
    for cw in ("balanced", "none", {0: 1.0, 1: 1.5}, {0: 1.5, 1: 1.0}, {0: 2.0, 1: 1.0}):
        label = cw if isinstance(cw, str) else f"w0={cw[0]}_w1={cw[1]}"
        for sname, X in sets.items():
            # tune C under this class weight
            factory = lambda C, cw=cw: make_pipe(C=C, class_weight=cw)
            Cstar, _ = tune_C(X[explore], y[explore], [0.1, 0.3, 1.0, 3.0, 10.0], factory)
            ev = eval_confirm(factory(Cstar), X, y, explore, confirm)
            la = loo_acc(lambda c, C=Cstar, cw=cw: make_pipe(C=C, class_weight=cw), X, y, C=Cstar)
            rm, rs, _ = repeated_acc(
                lambda c, C=Cstar, cw=cw: make_pipe(C=C, class_weight=cw), X, y, C=Cstar, n=20
            )
            rows.append(
                {
                    "axis": "class_weight",
                    "setting": label,
                    "feature_set": sname,
                    **ev,
                    "loo_acc": la,
                    "rep_acc_mean": rm,
                    "rep_acc_std": rs,
                    "C": Cstar,
                }
            )

    # ---------- 4) penalty / solver ----------
    print("4) penalty/solver...")
    pen_cfgs = [
        ("l2", "lbfgs"),
        ("l2", "liblinear"),
        ("l2", "saga"),
        ("l1", "liblinear"),
        ("l1", "saga"),
        ("elasticnet", "saga"),
    ]
    for penalty, solver in pen_cfgs:
        for sname, X in sets.items():
            factory = lambda C, p=penalty, s=solver: make_pipe(C=C, penalty=p, solver=s)
            try:
                Cstar, _ = tune_C(X[explore], y[explore], [0.1, 0.3, 1.0, 3.0, 10.0], factory)
                ev = eval_confirm(factory(Cstar), X, y, explore, confirm)
                la = loo_acc(lambda c, C=Cstar, p=penalty, s=solver: make_pipe(C=C, penalty=p, solver=s), X, y, C=Cstar)
            except Exception as e:
                print(f"  skip {penalty}/{solver} {sname}: {e}")
                continue
            rows.append(
                {
                    "axis": "penalty_solver",
                    "setting": f"{penalty}/{solver}",
                    "feature_set": sname,
                    **ev,
                    "loo_acc": la,
                    "C": Cstar,
                }
            )

    # ---------- 5) scaler / imputer ----------
    print("5) scaler/imputer...")
    for scaler in ("standard", "robust", "minmax", "none"):
        for impute in ("median", "mean"):
            for sname, X in sets.items():
                factory = lambda C, sc=scaler, im=impute: make_pipe(C=C, scaler=sc, impute=im)
                Cstar, _ = tune_C(X[explore], y[explore], [0.1, 0.3, 1.0, 3.0, 10.0], factory)
                ev = eval_confirm(factory(Cstar), X, y, explore, confirm)
                la = loo_acc(
                    lambda c, C=Cstar, sc=scaler, im=impute: make_pipe(C=C, scaler=sc, impute=im),
                    X,
                    y,
                    C=Cstar,
                )
                rows.append(
                    {
                        "axis": "preprocess",
                        "setting": f"scaler={scaler}|impute={impute}",
                        "feature_set": sname,
                        **ev,
                        "loo_acc": la,
                        "C": Cstar,
                        "scaler": scaler,
                        "impute": impute,
                    }
                )

    # ---------- 6) decision threshold ----------
    print("6) thresholds...")
    # fit default tuned plus/locked once, sweep threshold on confirm
    for sname, X in sets.items():
        factory = lambda C: make_pipe(C=C)
        Cstar, _ = tune_C(X[explore], y[explore], [0.1, 0.3, 1.0, 3.0, 10.0], factory)
        model = make_pipe(C=Cstar).fit(X[explore], y[explore])
        prob = model.predict_proba(X[confirm])[:, 1]
        # also choose thr on explore via CV proxy: maximize explore F1 on train probs with CV
        # simple: sweep thr on confirm for reporting sensitivity (note: confirm thr sweep is diagnostic)
        for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
            pred = (prob >= thr).astype(int)
            rows.append(
                {
                    "axis": "threshold_confirm_diag",
                    "setting": f"thr={thr}",
                    "feature_set": sname,
                    "confirm_acc": float(accuracy_score(y[confirm], pred)),
                    "confirm_f1": float(f1_score(y[confirm], pred, zero_division=0)),
                    "confirm_auc": float(roc_auc_score(y[confirm], prob)),
                    "C": Cstar,
                    "threshold": thr,
                    "note": "diagnostic_only_threshold_on_confirm",
                }
            )
        # honest thr: select on explore LOO probs, apply to confirm
        loo_prob = np.zeros(len(y), float)
        for tr, te in LeaveOneOut().split(X[explore]):
            # map explore-local indices
            pass
        # proper explore-only LOO:
        ex_idx = np.where(explore)[0]
        Xex, yex = X[explore], y[explore]
        loo_p = np.zeros(len(yex), float)
        for tr, te in LeaveOneOut().split(Xex):
            m = make_pipe(C=Cstar).fit(Xex[tr], yex[tr])
            loo_p[te] = m.predict_proba(Xex[te])[:, 1]
        best_thr, best_f1 = 0.5, -1.0
        for thr in np.linspace(0.2, 0.8, 25):
            f1 = f1_score(yex, (loo_p >= thr).astype(int), zero_division=0)
            if f1 > best_f1:
                best_f1, best_thr = f1, float(thr)
        pred_c = (prob >= best_thr).astype(int)
        rows.append(
            {
                "axis": "threshold_explore_selected",
                "setting": f"thr={best_thr:.3f}",
                "feature_set": sname,
                "confirm_acc": float(accuracy_score(y[confirm], pred_c)),
                "confirm_f1": float(f1_score(y[confirm], pred_c, zero_division=0)),
                "confirm_auc": float(roc_auc_score(y[confirm], prob)),
                "C": Cstar,
                "threshold": best_thr,
                "explore_loo_f1_at_thr": float(best_f1),
            }
        )

    # ---------- 7) split seeds / ratios (settings on data protocol) ----------
    print("7) split settings...")
    for ts in (0.5, 0.6, 0.65, 0.7, 0.8):
        for seed in range(15):
            tr, te = next(
                StratifiedShuffleSplit(n_splits=1, train_size=ts, random_state=seed).split(
                    np.zeros(len(y)), y
                )
            )
            for sname, X in sets.items():
                factory = lambda C: make_pipe(C=C)
                Cstar, _ = tune_C(X[tr], y[tr], [0.1, 0.3, 1.0, 3.0, 10.0], factory)
                m = make_pipe(C=Cstar).fit(X[tr], y[tr])
                pred = m.predict(X[te])
                rows.append(
                    {
                        "axis": "split_protocol",
                        "setting": f"ts={ts}",
                        "feature_set": sname,
                        "confirm_acc": float(accuracy_score(y[te], pred)),  # reuse field as test acc
                        "confirm_f1": float(f1_score(y[te], pred, zero_division=0)),
                        "C": Cstar,
                        "train_size": ts,
                        "seed": seed,
                        "n_train": len(tr),
                        "n_test": len(te),
                    }
                )

    # ---------- 8) max_iter / tol sensitivity (should be flat) ----------
    print("8) optimizer settings...")
    for max_iter in (200, 1000, 5000):
        for sname, X in sets.items():
            factory = lambda C, mi=max_iter: make_pipe(C=C, max_iter=mi)
            Cstar, _ = tune_C(X[explore], y[explore], [0.1, 1.0, 10.0], factory)
            ev = eval_confirm(factory(Cstar), X, y, explore, confirm)
            rows.append(
                {
                    "axis": "optimizer",
                    "setting": f"max_iter={max_iter}",
                    "feature_set": sname,
                    **ev,
                    "C": Cstar,
                }
            )

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "settings_sweep_raw.csv", index=False)

    # Head-to-head deltas where both sets present for same axis/setting(/seed)
    h2h = []
    for axis, sub in res.groupby("axis"):
        key_cols = [c for c in ("setting", "seed", "train_size", "threshold", "C") if c in sub.columns]
        # For C axis, setting already encodes C; drop C from keys to avoid mismatch
        if axis == "C":
            key_cols = ["setting"]
        elif axis in ("split_protocol",):
            key_cols = ["setting", "seed", "train_size"]
        elif axis.startswith("threshold"):
            key_cols = ["setting"]
        else:
            key_cols = ["setting"]
        a = sub[sub.feature_set == "locked5"].set_index(key_cols)
        b = sub[sub.feature_set == "plus3"].set_index(key_cols)
        common = a.index.intersection(b.index)
        if len(common) == 0:
            continue
        d = (b.loc[common, "confirm_acc"] - a.loc[common, "confirm_acc"]).to_numpy(float)
        h2h.append(
            {
                "axis": axis,
                "n_pairs": int(len(d)),
                "locked_mean": float(a.loc[common, "confirm_acc"].mean()),
                "plus_mean": float(b.loc[common, "confirm_acc"].mean()),
                "delta_mean": float(d.mean()),
                "delta_std": float(d.std(ddof=0)),
                "frac_plus_ge": float(np.mean(d >= 0)),
                "frac_plus_better": float(np.mean(d > 0)),
                "plus_acc_min": float(b.loc[common, "confirm_acc"].min()),
                "plus_acc_max": float(b.loc[common, "confirm_acc"].max()),
            }
        )
    h2h_df = pd.DataFrame(h2h).sort_values("delta_mean", ascending=False)
    h2h_df.to_csv(OUT / "settings_head_to_head.csv", index=False)

    # Plus3-only stability summaries per axis
    plus_only = []
    for axis, sub in res[res.feature_set == "plus3"].groupby("axis"):
        plus_only.append(
            {
                "axis": axis,
                "n": int(len(sub)),
                "acc_mean": float(sub["confirm_acc"].mean()),
                "acc_std": float(sub["confirm_acc"].std(ddof=0)),
                "acc_min": float(sub["confirm_acc"].min()),
                "acc_max": float(sub["confirm_acc"].max()),
                "best_setting": str(sub.loc[sub["confirm_acc"].idxmax(), "setting"]),
                "worst_setting": str(sub.loc[sub["confirm_acc"].idxmin(), "setting"]),
            }
        )
    plus_sum = pd.DataFrame(plus_only).sort_values("acc_mean", ascending=False)
    plus_sum.to_csv(OUT / "plus3_settings_stability.csv", index=False)

    # Baseline reference: protocol default (C tuned default grid)
    factory = lambda C: make_pipe(C=C)
    C_def, _ = tune_C(X8[explore], y[explore], [0.1, 0.3, 1.0, 3.0, 10.0], factory)
    base_ev = eval_confirm(make_pipe(C=C_def), X8, y, explore, confirm)

    # How often plus >= locked across all paired rows
    overall_delta = float(h2h_df["delta_mean"].mean()) if len(h2h_df) else float("nan")
    overall_frac = float(np.average(h2h_df["frac_plus_ge"], weights=h2h_df["n_pairs"])) if len(h2h_df) else float("nan")

    verdict = (
        "plus3_stable_across_settings"
        if (overall_frac >= 0.7 and plus_sum["acc_std"].max() < 0.15)
        else "plus3_settings_sensitive_or_mixed"
    )

    summary = {
        "protocol": "plus3_settings_sweep_v1",
        "default_plus_C": C_def,
        "default_plus_confirm": base_ev,
        "head_to_head": h2h_df.to_dict(orient="records"),
        "plus_stability_by_axis": plus_sum.to_dict(orient="records"),
        "overall_mean_delta_plus_minus_locked": overall_delta,
        "overall_weighted_frac_plus_ge_locked": overall_frac,
        "verdict": verdict,
    }
    (OUT / "settings_sweep_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Plots
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    # C sweep
    csub = res[res.axis == "C"]
    for sname, color in (("locked5", "#4c78a8"), ("plus3", "#2ca02c")):
        s = csub[csub.feature_set == sname].sort_values("C")
        axes[0, 0].plot(s["C"], s["confirm_acc"], "-o", label=f"{sname} confirm", color=color)
        axes[0, 0].plot(s["C"], s["loo_acc"], "--", label=f"{sname} loo", color=color, alpha=0.7)
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_title("C sensitivity")
    axes[0, 0].set_xlabel("C")
    axes[0, 0].legend(fontsize=7)

    # preprocess
    psub = res[(res.axis == "preprocess") & (res.feature_set == "plus3")]
    axes[0, 1].barh(psub["setting"], psub["confirm_acc"], color="#2ca02c")
    axes[0, 1].axvline(base_ev["confirm_acc"], color="#333", ls="--")
    axes[0, 1].set_title("Plus3 preprocess settings (confirm)")

    # threshold explore-selected vs diag
    tsub = res[(res.axis == "threshold_confirm_diag") & (res.feature_set == "plus3")].sort_values("threshold")
    axes[1, 0].plot(tsub["threshold"], tsub["confirm_acc"], "-o", label="confirm thr sweep (diag)")
    tsel = res[(res.axis == "threshold_explore_selected") & (res.feature_set == "plus3")]
    if len(tsel):
        axes[1, 0].scatter(tsel["threshold"], tsel["confirm_acc"], s=80, c="red", label="explore-selected thr")
    axes[1, 0].set_title("Threshold sensitivity")
    axes[1, 0].legend(fontsize=7)

    # split protocol mean by train_size
    sp = res[res.axis == "split_protocol"]
    g = sp.groupby(["train_size", "feature_set"])["confirm_acc"].mean().unstack("feature_set")
    if "locked5" in g and "plus3" in g:
        axes[1, 1].plot(g.index, g["locked5"], "-o", label="locked5")
        axes[1, 1].plot(g.index, g["plus3"], "-o", label="plus3")
        axes[1, 1].legend()
    axes[1, 1].set_title("Split train_size mean test Acc")
    axes[1, 1].set_xlabel("train_size")
    fig.tight_layout()
    fig.savefig(OUT / "settings_sweep_overview.png", dpi=140)
    plt.close(fig)

    # Report
    # highlight notable rows for plus3
    notable = []
    for axis, sub in res[res.feature_set == "plus3"].groupby("axis"):
        best = sub.loc[sub["confirm_acc"].idxmax()]
        worst = sub.loc[sub["confirm_acc"].idxmin()]
        notable.append(
            f"- **{axis}**: best `{best['setting']}` acc={best['confirm_acc']:.3f}; "
            f"worst `{worst['setting']}` acc={worst['confirm_acc']:.3f}"
        )

    lines = [
        "# Plus3 settings-sensitivity validation",
        "",
        "Frozen features (`LOCKED_PLUS_STRICT3.json`). No feature reselection / no new episodes.",
        f"Default protocol-tuned plus3 confirm: **{base_ev['confirm_acc']:.3f}** (C={C_def}).",
        f"Verdict: **{verdict}**",
        "",
        "## Head-to-head (plus − locked) by settings axis",
        "",
        "```",
        h2h_df.round(3).to_string(index=False),
        "```",
        "",
        f"Overall weighted P(plus≥locked) ≈ **{overall_frac:.2f}**, mean Δ ≈ **{overall_delta:+.3f}**",
        "",
        "## Plus3 stability by axis",
        "",
        "```",
        plus_sum.round(3).to_string(index=False),
        "```",
        "",
        "## Notable plus3 best/worst settings",
        "",
        *notable,
        "",
        "## Axes swept",
        "",
        "1. LogReg `C` grid",
        "2. C-tuning grids × inner CV folds",
        "3. `class_weight` variants",
        "4. penalty/solver (`l2/l1/elasticnet`)",
        "5. scaler/imputer combos",
        "6. decision threshold (explore-selected + confirm diagnostic sweep)",
        "7. split train_size × seeds",
        "8. optimizer `max_iter`",
        "",
        "Artifacts: `settings_sweep_raw.csv`, `settings_head_to_head.csv`, `settings_sweep_overview.png`",
        "",
    ]
    (OUT / "settings_sweep_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=== settings sweep done ===")
    print(h2h_df[["axis", "delta_mean", "frac_plus_ge", "plus_mean"]].to_string(index=False))
    print("verdict:", verdict)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
