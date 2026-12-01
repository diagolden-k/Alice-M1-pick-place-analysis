"""Sweep k=3..9 (focus add 6..8) and pick final shortlist size + features.

For each k:
  - curated prefix by subset-stability frequency
  - grow-from-k5 shortlist
  - enum best LOO subset of stable9 (optimistic reference)
  - nested best-subset 5-fold (honest)
  - nested stability top-k from pool40 (honest)

Then run extra stress (.632, adversarial, noise, episode-order, vote)
on curated k=5..9 and emit a final recommendation.
"""

from __future__ import annotations

import itertools
import json
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import LeaveOneOut, StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

import validate_stable9_extra as v  # noqa: E402
import validate_tiny_feature_sets as t  # noqa: E402

OUT = ROOT / "ml" / "outputs" / "final_feature_count"
STAB_JSON = ROOT / "ml" / "outputs" / "stable_features_tvt" / "stable_feature_list.json"

# Evidence order: mean selection frequency (stable9 ranking)
FREQ_ORDER = [
    "approach_speed_maxabs",
    "approach_track_err_std",
    "lift_closure_std",
    "prop_tilt_pitch_release",
    "carry_right_vy_mean",
    "carry_right_track_err_std",
    "prop_retreat_burst_speed",
    "carry_right_vz_mean",
    "lift_duration",
]

# Grow from previously preferred k5
K5_CORE = [
    "carry_right_vy_mean",
    "approach_speed_maxabs",
    "approach_track_err_std",
    "lift_closure_std",
    "prop_retreat_burst_speed",
]
GROW_AFTER_K5 = [
    "prop_tilt_pitch_release",
    "carry_right_track_err_std",
    "carry_right_vz_mean",
    "lift_duration",
]


def curated_for_k(k: int) -> dict[str, list[str]]:
    out = {}
    out[f"k{k}_freq_prefix"] = FREQ_ORDER[:k]
    if k >= 5:
        grow = K5_CORE + GROW_AFTER_K5[: max(0, k - 5)]
        out[f"k{k}_grow_from_k5"] = grow[:k]
    return out


def nested_stability_k(X40, y, pool40, k: int, cv) -> dict:
    pred = np.zeros(len(y), dtype=int)
    chosen = []
    for fold_i, (tr, te) in enumerate(cv.split(X40, y)):
        idx = v.select_stable_on_train(
            X40[tr], y[tr], k=k, seed=v.RANDOM_STATE + fold_i * 17
        )
        chosen.append([pool40[j] for j in idx])
        pipe = v.make_pipe()
        pipe.fit(X40[tr][:, idx], y[tr])
        pred[te] = pipe.predict(X40[te][:, idx])
    sets = [set(c) for c in chosen]
    jacc = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            jacc.append(len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j])))
    return {
        "cv5_acc": float(accuracy_score(y, pred)),
        "cv5_f1": float(f1_score(y, pred, zero_division=0)),
        "feature_jaccard": float(np.mean(jacc) if jacc else 1.0),
        "intersection": sorted(set.intersection(*sets)) if sets else [],
        "fold_features": chosen,
    }


def stress_fixed(X, y, episodes, name: str, feats: list[str]) -> dict:
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=v.RANDOM_STATE)
    loo = LeaveOneOut()
    _, m5 = v.oof_fixed(X, y, cv5)
    _, mloo = v.oof_fixed(X, y, loo)
    boot = v.bootstrap_632(X, y, n_boot=v.N_BOOT)
    adv = v.adversarial_splits(X, y, n_splits=v.N_ADV)
    noise = v.noise_robustness(X, y, n_rep=20)
    stab = v.prediction_stability(X, y, n_boot=120)
    temporal = v.episode_order_split(X, y, episodes)
    tvt = t.tvt_mean(X, y, n_splits=30)
    return {
        "name": name,
        "k": len(feats),
        "features": feats,
        "cv5_acc": m5["accuracy"],
        "loo_acc": mloo["accuracy"],
        **tvt,
        "apparent": boot["apparent_acc"],
        "acc_632": boot["acc_632"],
        "acc_632plus": boot["acc_632plus"],
        "adv_mean": float(
            adv.loc[adv.kind == "adversarial_dissimilar", "test_acc"].mean()
        ),
        "rand_mean": float(adv.loc[adv.kind == "random_stratified", "test_acc"].mean()),
        "noise_s1": float(
            noise.loc[noise.noise_sigma_mult == 1.0, "cv5_acc_mean"].iloc[0]
        ),
        "vote_agree": stab["mean_vote_agreement"],
        "oob_maj": stab["oob_majority_acc"],
        "early_to_late": temporal["train_early_test_late"].get("accuracy"),
        "late_to_early": temporal["train_late_test_early"].get("accuracy"),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, y, episodes, X40, X9, pool40, stable9 = v.load_data()
    # reorder X9 columns to stable9 list order used by name map
    name_to_idx = {n: i for i, n in enumerate(stable9)}
    assert set(FREQ_ORDER) == set(stable9)

    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=v.RANDOM_STATE)
    rows = []
    enum_top = {}

    print(f"N={len(y)} stable9={len(stable9)}", flush=True)

    # ---- per-k sweep ----
    for k in range(3, 10):
        print(f"\n===== k={k} =====", flush=True)

        # curated
        for cname, feats in curated_for_k(k).items():
            idx = [name_to_idx[f] for f in feats]
            r = t.evaluate_fixed(X9[:, idx], y, cname, feats)
            r["family"] = "curated"
            rows.append(r)
            print(
                f"  curated {cname}: loo={r['loo_acc']:.3f} cv5={r['cv5_acc']:.3f} "
                f"tvt={r['tvt_acc_mean']:.3f}",
                flush=True,
            )

        # enum best LOO (optimistic)
        ranked = t.rank_all_subsets_loo(X9, y, stable9, k)
        ranked.to_csv(OUT / f"all_subsets_k{k}_loo.csv", index=False)
        best = ranked.iloc[0]
        enum_top[k] = best["features"].split(",")
        feats = enum_top[k]
        idx = [name_to_idx[f] for f in feats]
        r = t.evaluate_fixed(X9[:, idx], y, f"enum_best_loo_k{k}", feats)
        r["protocol"] = "enum_best_loo_optimistic"
        r["family"] = "enum"
        rows.append(r)
        print(
            f"  enum best: loo={r['loo_acc']:.3f} cv5={r['cv5_acc']:.3f} feats={feats}",
            flush=True,
        )

        # nested best-subset from stable9
        nbs = t.nested_best_subset(X9, y, stable9, k, cv5, tag="cv5")
        rows.append(
            {
                "name": nbs["name"],
                "k": k,
                "features": ",".join(nbs["features"]),
                "cv5_acc": nbs["cv5_acc"],
                "cv5_f1": nbs["cv5_f1"],
                "loo_acc": np.nan,
                "loo_f1": np.nan,
                "tvt_acc_mean": np.nan,
                "tvt_acc_std": np.nan,
                "tvt_acc_q05": np.nan,
                "tvt_acc_q50": np.nan,
                "perm_pvalue": np.nan,
                "feature_jaccard": nbs["feature_jaccard"],
                "protocol": "nested_best_subset",
                "family": "nested_subset",
                "fold_features": json.dumps(nbs["fold_features"]),
            }
        )
        print(
            f"  nested subset: cv5={nbs['cv5_acc']:.3f} jacc={nbs['feature_jaccard']:.3f} "
            f"inter={nbs['features']}",
            flush=True,
        )

        # nested stability k from pool40
        ns = nested_stability_k(X40, y, pool40, k, cv5)
        rows.append(
            {
                "name": f"nested_stability_k{k}",
                "k": k,
                "features": ",".join(ns["intersection"]),
                "cv5_acc": ns["cv5_acc"],
                "cv5_f1": ns["cv5_f1"],
                "loo_acc": np.nan,
                "loo_f1": np.nan,
                "tvt_acc_mean": np.nan,
                "tvt_acc_std": np.nan,
                "tvt_acc_q05": np.nan,
                "tvt_acc_q50": np.nan,
                "perm_pvalue": np.nan,
                "feature_jaccard": ns["feature_jaccard"],
                "protocol": "nested_stability",
                "family": "nested_stability",
                "fold_features": json.dumps(ns["fold_features"]),
            }
        )
        print(
            f"  nested stability: cv5={ns['cv5_acc']:.3f} jacc={ns['feature_jaccard']:.3f} "
            f"inter={ns['intersection']}",
            flush=True,
        )

    # stable9 full as reference curated
    r9 = t.evaluate_fixed(X9, y, "stable9", stable9)
    r9["family"] = "curated"
    rows.append(r9)

    res = pd.DataFrame(rows)
    # normalize features column
    res["features"] = res["features"].apply(
        lambda x: ",".join(x) if isinstance(x, list) else x
    )
    res.to_csv(OUT / "k_sweep_comparison.csv", index=False)

    # ---- stress on preferred curated chain k5..9 ----
    print("\n===== stress k=5..9 curated =====", flush=True)
    stress_rows = []
    candidates = {
        5: ("k5_grow_from_k5", K5_CORE),
        6: ("k6_grow_from_k5", K5_CORE + GROW_AFTER_K5[:1]),
        7: ("k7_grow_from_k5", K5_CORE + GROW_AFTER_K5[:2]),
        8: ("k8_grow_from_k5", K5_CORE + GROW_AFTER_K5[:3]),
        9: ("stable9", FREQ_ORDER),  # same 9 features
    }
    # also freq_prefix variants
    for k in (6, 7, 8):
        candidates[f"freq{k}"] = (f"k{k}_freq_prefix", FREQ_ORDER[:k])

    for key, (name, feats) in candidates.items():
        idx = [name_to_idx[f] for f in feats]
        st = stress_fixed(X9[:, idx], y, episodes, name, feats)
        # attach nested stability for that k
        ns = nested_stability_k(X40, y, pool40, len(feats), cv5)
        st["nested_stab_cv5"] = ns["cv5_acc"]
        st["soft_delta_cv5"] = st["cv5_acc"] - ns["cv5_acc"]
        st["nested_stab_jaccard"] = ns["feature_jaccard"]
        stress_rows.append(st)
        print(
            f"  {name}: loo={st['loo_acc']:.3f} tvt={st['tvt_acc_mean']:.3f} "
            f".632={st['acc_632']:.3f} adv={st['adv_mean']:.3f} "
            f"nested={st['nested_stab_cv5']:.3f} softΔ={st['soft_delta_cv5']:.3f}",
            flush=True,
        )

    stress = pd.DataFrame(stress_rows)
    stress["features"] = stress["features"].apply(
        lambda x: ",".join(x) if isinstance(x, list) else x
    )
    stress.to_csv(OUT / "k5_to_k9_stress.csv", index=False)

    # ---- pick final ----
    # Prefer grow_from_k5 chain + stable9; score = 0.35*loo + 0.25*tvt + 0.25*.632 + 0.15*adv
    # with soft_delta penalty and prefer smaller k when within 0.02 of best score
    chain = stress[stress.name.str.contains("grow_from_k5|stable9")].copy()
    chain["score"] = (
        0.35 * chain["loo_acc"]
        + 0.25 * chain["tvt_acc_mean"]
        + 0.25 * chain["acc_632"]
        + 0.15 * chain["adv_mean"]
        - 0.15 * chain["soft_delta_cv5"].clip(lower=0)
    )
    chain = chain.sort_values(["score", "k"], ascending=[False, True])
    best = chain.iloc[0]
    # pareto-ish: among rows within 0.015 of best score, pick smallest k
    near = chain[chain["score"] >= float(best["score"]) - 0.015].sort_values("k")
    final = near.iloc[0]

    # feature frequency across enum tops + nested intersections
    feat_votes = {f: 0 for f in stable9}
    for k, feats in enum_top.items():
        for f in feats:
            feat_votes[f] += 1
    # nested subset intersections from res
    for _, row in res[res.family == "nested_subset"].iterrows():
        feats = [f for f in str(row["features"]).split(",") if f]
        for f in feats:
            if f in feat_votes:
                feat_votes[f] += 1

    recommendation = {
        "final_k": int(final["k"]),
        "final_name": final["name"],
        "final_features": final["features"].split(","),
        "metrics": {
            "cv5_acc": float(final["cv5_acc"]),
            "loo_acc": float(final["loo_acc"]),
            "tvt_acc_mean": float(final["tvt_acc_mean"]),
            "tvt_acc_std": float(final["tvt_acc_std"]),
            "acc_632": float(final["acc_632"]),
            "adv_mean": float(final["adv_mean"]),
            "nested_stab_cv5": float(final["nested_stab_cv5"]),
            "soft_delta_cv5": float(final["soft_delta_cv5"]),
            "score": float(final["score"]),
        },
        "runner_up": {
            "name": chain.iloc[1]["name"] if len(chain) > 1 else None,
            "k": int(chain.iloc[1]["k"]) if len(chain) > 1 else None,
            "features": chain.iloc[1]["features"].split(",") if len(chain) > 1 else None,
            "score": float(chain.iloc[1]["score"]) if len(chain) > 1 else None,
        },
        "selection_rule": (
            "score=0.35*LOO+0.25*TVT+0.25*.632+0.15*adv-0.15*softΔ; "
            "among within 0.015 of best score, choose smallest k on grow_from_k5/stable9 chain"
        ),
        "enum_top_by_k": {str(k): v for k, v in enum_top.items()},
        "feature_votes_enum_plus_nested_inter": feat_votes,
    }

    summary = {
        "recommendation": recommendation,
        "stress_chain": chain.to_dict(orient="records"),
        "curated_by_k": (
            res[res.family == "curated"][
                ["name", "k", "cv5_acc", "loo_acc", "tvt_acc_mean", "tvt_acc_std", "features"]
            ].to_dict(orient="records")
        ),
        "nested_by_k": (
            res[res.family.isin(["nested_subset", "nested_stability"])][
                ["name", "k", "family", "cv5_acc", "feature_jaccard", "features"]
            ].to_dict(orient="records")
        ),
    }
    (OUT / "final_feature_recommendation.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # plots
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    # curated grow + freq vs k
    grow = res[res.name.str.contains(r"grow_from_k5|freq_prefix|^stable9$", regex=True)].copy()
    for label, pat, style in [
        ("grow_from_k5", r"grow_from_k5|^stable9$", "-o"),
        ("freq_prefix", r"freq_prefix", "-s"),
    ]:
        sub = grow[grow.name.str.contains(pat, regex=True)].sort_values("k")
        if len(sub) == 0:
            continue
        axes[0].plot(sub["k"], sub["loo_acc"], style, label=f"{label} LOO")
        axes[0].plot(sub["k"], sub["tvt_acc_mean"], style.replace("o", "^").replace("s", "v"), label=f"{label} TVT", alpha=0.8)
    nest = res[res.family == "nested_stability"].sort_values("k")
    axes[0].plot(nest["k"], nest["cv5_acc"], "-x", color="#E45756", label="nested stability CV5")
    axes[0].axhline(0.5625, color="gray", ls="--", lw=1)
    axes[0].set_xlabel("k")
    axes[0].set_ylabel("Accuracy")
    axes[0].set_title("Accuracy vs feature count")
    axes[0].legend(fontsize=7)
    axes[0].set_xticks(range(3, 10))

    # stress score bars
    chain_plot = chain.sort_values("k")
    axes[1].bar(chain_plot["name"], chain_plot["score"], color="#4C78A8")
    axes[1].set_xticklabels(chain_plot["name"], rotation=25, ha="right", fontsize=8)
    axes[1].set_ylabel("composite score")
    axes[1].set_title("Final chain ranking")
    # highlight final
    fig.tight_layout()
    fig.savefig(OUT / "final_k_sweep.png", dpi=150)
    plt.close(fig)

    # markdown report
    final_feats = recommendation["final_features"]
    lines = [
        "# Final feature-count recommendation (k=3..9, add 6..8)",
        "",
        "## Final choice",
        "",
        f"- **k = {recommendation['final_k']}** (`{recommendation['final_name']}`)",
        f"- Features ({len(final_feats)}):",
    ]
    for f in final_feats:
        lines.append(f"  1. `{f}`")
    m = recommendation["metrics"]
    lines.extend(
        [
            "",
            f"- LOO **{m['loo_acc']:.3f}**, 5-fold **{m['cv5_acc']:.3f}**, "
            f"TVT **{m['tvt_acc_mean']:.3f}±{m['tvt_acc_std']:.3f}**",
            f"- .632 **{m['acc_632']:.3f}**, adversarial **{m['adv_mean']:.3f}**",
            f"- Nested stability 5-fold **{m['nested_stab_cv5']:.3f}**, soft Δ **{m['soft_delta_cv5']:.3f}**",
            f"- Composite score **{m['score']:.3f}**",
            f"- Runner-up: `{recommendation['runner_up']['name']}` "
            f"(k={recommendation['runner_up']['k']}, score={recommendation['runner_up']['score']:.3f})",
            f"- Rule: {recommendation['selection_rule']}",
            "",
            "## Curated grow_from_k5 / freq_prefix",
            "",
            res[res.family == "curated"][
                ["name", "k", "cv5_acc", "loo_acc", "tvt_acc_mean", "tvt_acc_std", "features"]
            ]
            .sort_values(["k", "name"])
            .to_string(index=False),
            "",
            "## Nested honest by k",
            "",
            res[res.family.isin(["nested_subset", "nested_stability"])][
                ["name", "k", "family", "cv5_acc", "feature_jaccard", "features"]
            ]
            .sort_values(["family", "k"])
            .to_string(index=False),
            "",
            "## Stress table (k5..9)",
            "",
            stress[
                [
                    "name",
                    "k",
                    "loo_acc",
                    "tvt_acc_mean",
                    "acc_632",
                    "adv_mean",
                    "nested_stab_cv5",
                    "soft_delta_cv5",
                    "features",
                ]
            ]
            .sort_values("k")
            .to_string(index=False),
            "",
            "## Feature votes (enum-top + nested-subset intersections)",
            "",
        ]
    )
    for f, c in sorted(feat_votes.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"- `{f}`: {c}")
    lines.extend(
        [
            "",
            "## Artifacts",
            "",
            "- `k_sweep_comparison.csv`",
            "- `k5_to_k9_stress.csv`",
            "- `final_feature_recommendation.json`",
            "- `all_subsets_k*_loo.csv`",
            "- `final_k_sweep.png`",
        ]
    )
    (OUT / "final_feature_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n=== FINAL ===", flush=True)
    print(json.dumps(recommendation, indent=2), flush=True)
    print(f"Wrote {OUT / 'final_feature_report.md'}", flush=True)


if __name__ == "__main__":
    main()
