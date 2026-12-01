"""Extra validation for fixed k4_uni_lofo and k5_stable_top (same suite as stable9).

Checks per feature set:
  1. Fixed 5-fold / LOO baselines
  2. Nested reselect of size-k from pool40 (soft-leakage analog for the shortlist)
  3. Bootstrap .632 / .632+
  4. LOFO + univariate LOO
  5. Adversarial dissimilar splits
  6. Feature-noise robustness
  7. Bootstrap prediction-stability
  8. Episode-order split
"""

from __future__ import annotations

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

OUT = ROOT / "ml" / "outputs" / "k4_k5_extra_validation"

K4 = [
    "carry_right_vy_mean",
    "approach_speed_maxabs",
    "approach_track_err_std",
    "lift_closure_std",
]
K5 = [
    "carry_right_vy_mean",
    "approach_speed_maxabs",
    "approach_track_err_std",
    "lift_closure_std",
    "prop_retreat_burst_speed",
]

SETS = {
    "k4_uni_lofo": K4,
    "k5_stable_top": K5,
}


def nested_reselect_k(X_pool, y, names, k: int, cv) -> dict:
    """Train-only |d|+corr-prune top-k from pool40 each fold (soft-leakage analog)."""
    pred = np.zeros(len(y), dtype=int)
    chosen = []
    for fold_i, (tr, te) in enumerate(cv.split(X_pool, y)):
        d = np.array(
            [v.cohens_d_abs(X_pool[tr, j], y[tr]) for j in range(X_pool.shape[1])]
        )
        idx = v.corr_prune_topk(X_pool[tr], d, k=k, thr=v.CORR_THR)
        chosen.append([names[j] for j in idx])
        pipe = v.make_pipe()
        pipe.fit(X_pool[tr][:, idx], y[tr])
        pred[te] = pipe.predict(X_pool[te][:, idx])
    sets = [set(c) for c in chosen]
    jacc = []
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            jacc.append(len(sets[i] & sets[j]) / max(1, len(sets[i] | sets[j])))
    inter = set.intersection(*sets) if sets else set()
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "feature_jaccard": float(np.mean(jacc) if jacc else 1.0),
        "intersection": sorted(inter),
        "fold_features": chosen,
        "mean_overlap_with_fixed": None,  # filled by caller
    }


def overlap_rate(fold_features: list[list[str]], fixed: list[str]) -> float:
    rates = [len(set(f) & set(fixed)) / max(1, len(f)) for f in fold_features]
    return float(np.mean(rates))


def run_one(name: str, feats: list[str], df, y, episodes, X40, pool40) -> dict:
    print(f"\n======== {name} (k={len(feats)}) ========", flush=True)
    X = df[feats].to_numpy(float)
    cv5 = StratifiedKFold(n_splits=5, shuffle=True, random_state=v.RANDOM_STATE)
    loo = LeaveOneOut()

    # 1) fixed baselines
    _, m5 = v.oof_fixed(X, y, cv5)
    _, m_loo = v.oof_fixed(X, y, loo)
    print(f"[1] fixed 5-fold={m5['accuracy']:.3f} LOO={m_loo['accuracy']:.3f}", flush=True)

    # 2a) nested top-|d| k from pool40
    nested5 = nested_reselect_k(X40, y, pool40, k=len(feats), cv=cv5)
    nested_loo = nested_reselect_k(X40, y, pool40, k=len(feats), cv=loo)
    nested5["mean_overlap_with_fixed"] = overlap_rate(nested5["fold_features"], feats)
    nested_loo["mean_overlap_with_fixed"] = overlap_rate(nested_loo["fold_features"], feats)
    soft5 = m5["accuracy"] - nested5["accuracy"]
    soft_loo = m_loo["accuracy"] - nested_loo["accuracy"]
    print(
        f"[2a] nested pool top-k: 5-fold={nested5['accuracy']:.3f} "
        f"LOO={nested_loo['accuracy']:.3f} Δsoft 5fold={soft5:.3f} LOO={soft_loo:.3f} "
        f"jaccard={nested5['feature_jaccard']:.3f} overlap={nested5['mean_overlap_with_fixed']:.3f}",
        flush=True,
    )

    # 2b) nested stability selection with same k (parity with stable9 extra)
    def nested_stability_k(cv):
        pred = np.zeros(len(y), dtype=int)
        chosen = []
        for fold_i, (tr, te) in enumerate(cv.split(X40, y)):
            idx = v.select_stable_on_train(
                X40[tr],
                y[tr],
                k=len(feats),
                seed=v.RANDOM_STATE + fold_i * 17,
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
            "accuracy": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0)),
            "feature_jaccard": float(np.mean(jacc) if jacc else 1.0),
            "intersection": sorted(set.intersection(*sets)) if sets else [],
            "fold_features": chosen,
            "mean_overlap_with_fixed": overlap_rate(chosen, feats),
        }

    stab_cv = nested_stability_k(cv5)
    stab_loo = nested_stability_k(loo)
    soft_stab5 = m5["accuracy"] - stab_cv["accuracy"]
    soft_stab_loo = m_loo["accuracy"] - stab_loo["accuracy"]
    print(
        f"[2b] nested stability k={len(feats)}: 5-fold={stab_cv['accuracy']:.3f} "
        f"LOO={stab_loo['accuracy']:.3f} Δsoft 5fold={soft_stab5:.3f} LOO={soft_stab_loo:.3f} "
        f"jaccard={stab_cv['feature_jaccard']:.3f} overlap={stab_cv['mean_overlap_with_fixed']:.3f}",
        flush=True,
    )

    # 3) bootstrap .632
    boot = v.bootstrap_632(X, y, n_boot=v.N_BOOT)
    print(
        f"[3] apparent={boot['apparent_acc']:.3f} .632={boot['acc_632']:.3f} "
        f".632+={boot['acc_632plus']:.3f}",
        flush=True,
    )

    # 4) LOFO / univariate
    lofo, uni = v.lofo_loo(X, y, feats)
    print("[4] LOFO worst drops:", flush=True)
    print(lofo.sort_values("delta_acc").head(4).to_string(index=False), flush=True)

    # 5) adversarial
    adv = v.adversarial_splits(X, y, n_splits=v.N_ADV)
    adv_sum = (
        adv.groupby("kind")["test_acc"].agg(["mean", "std", "min"]).reset_index()
    )
    print("[5] adversarial:", flush=True)
    print(adv_sum.to_string(index=False), flush=True)

    # 6) noise
    noise = v.noise_robustness(X, y)
    print("[6] noise:", flush=True)
    print(noise.to_string(index=False), flush=True)

    # 7) prediction stability
    stab = v.prediction_stability(X, y, n_boot=150)
    print(
        f"[7] agreement={stab['mean_vote_agreement']:.3f} "
        f"frac>=0.8={stab['frac_episodes_agreement_ge_0.8']:.3f} "
        f"oob={stab['oob_majority_acc']:.3f}",
        flush=True,
    )

    # 8) episode-order
    temporal = v.episode_order_split(X, y, episodes)
    print("[8] episode-order:", json.dumps(temporal), flush=True)

    # verdict uses nested stability (parity with stable9 extra)
    notes = [
        f"soft Δ (fixed−nested pool topk): 5fold={soft5:.3f}, LOO={soft_loo:.3f}",
        f"soft Δ (fixed−nested stability): 5fold={soft_stab5:.3f}, LOO={soft_stab_loo:.3f}",
        f"bootstrap .632={boot['acc_632']:.3f}, .632+={boot['acc_632plus']:.3f} "
        f"(apparent={boot['apparent_acc']:.3f})",
        f"adversarial Acc={float(adv_sum.loc[adv_sum.kind=='adversarial_dissimilar','mean'].iloc[0]):.3f} "
        f"vs random={float(adv_sum.loc[adv_sum.kind=='random_stratified','mean'].iloc[0]):.3f}",
    ]
    if stab_cv["accuracy"] >= 0.75 and boot["acc_632"] >= 0.75 and soft_stab5 < 0.12:
        verdict = f"{name}_holds_under_extra_stress"
    elif stab_cv["accuracy"] >= 0.65 and boot["acc_632"] >= 0.70:
        verdict = f"{name}_signal_present_but_shortlist_optimistic"
    else:
        verdict = f"{name}_weak_after_nested_correction"

    return {
        "name": name,
        "k": len(feats),
        "features": feats,
        "verdict": verdict,
        "notes": notes,
        "fixed": {"cv5_acc": m5["accuracy"], "cv5_f1": m5["f1"], "loo_acc": m_loo["accuracy"], "loo_f1": m_loo["f1"]},
        "nested_pool_topk": {
            "cv5_acc": nested5["accuracy"],
            "cv5_f1": nested5["f1"],
            "loo_acc": nested_loo["accuracy"],
            "loo_f1": nested_loo["f1"],
            "feature_jaccard_cv5": nested5["feature_jaccard"],
            "intersection_cv5": nested5["intersection"],
            "mean_overlap_with_fixed_cv5": nested5["mean_overlap_with_fixed"],
            "soft_leakage_delta_cv5": float(soft5),
            "soft_leakage_delta_loo": float(soft_loo),
            "fold_features_cv5": nested5["fold_features"],
        },
        "nested_stability": {
            "cv5_acc": stab_cv["accuracy"],
            "cv5_f1": stab_cv["f1"],
            "loo_acc": stab_loo["accuracy"],
            "loo_f1": stab_loo["f1"],
            "feature_jaccard_cv5": stab_cv["feature_jaccard"],
            "intersection_cv5": stab_cv["intersection"],
            "mean_overlap_with_fixed_cv5": stab_cv["mean_overlap_with_fixed"],
            "soft_leakage_delta_cv5": float(soft_stab5),
            "soft_leakage_delta_loo": float(soft_stab_loo),
            "fold_features_cv5": stab_cv["fold_features"],
        },
        "bootstrap_632": boot,
        "lofo": lofo.to_dict(orient="records"),
        "univariate_loo": uni.sort_values("loo_acc", ascending=False).to_dict(orient="records"),
        "adversarial": {
            k: {
                "test_acc_mean": float(g["test_acc"].mean()),
                "test_acc_std": float(g["test_acc"].std()),
                "test_acc_min": float(g["test_acc"].min()),
            }
            for k, g in adv.groupby("kind")
        },
        "noise_robustness": noise.to_dict(orient="records"),
        "prediction_stability": {
            k: stab[k]
            for k in (
                "mean_vote_agreement",
                "frac_episodes_agreement_ge_0.8",
                "oob_majority_acc",
                "n_episodes_scored",
            )
        },
        "episode_order_split": temporal,
        "_tables": {
            "lofo": lofo,
            "uni": uni,
            "adv": adv,
            "noise": noise,
        },
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, y, episodes, X40, _X9, pool40, _stable9 = v.load_data()
    print(f"N={len(y)}", flush=True)

    all_results = {}
    summary_rows = []

    for name, feats in SETS.items():
        missing = [f for f in feats if f not in df.columns]
        if missing:
            raise RuntimeError(f"{name} missing: {missing}")
        r = run_one(name, feats, df, y, episodes, X40, pool40)
        tables = r.pop("_tables")
        all_results[name] = r

        # per-set artifacts
        sub = OUT / name
        sub.mkdir(parents=True, exist_ok=True)
        tables["lofo"].to_csv(sub / "lofo_loo.csv", index=False)
        tables["uni"].to_csv(sub / "univariate_loo.csv", index=False)
        tables["adv"].to_csv(sub / "adversarial_splits.csv", index=False)
        tables["noise"].to_csv(sub / "noise_robustness.csv", index=False)
        pd.DataFrame(
            [
                {"fold": i, "features": ",".join(fs)}
                for i, fs in enumerate(r["nested_pool_topk"]["fold_features_cv5"])
            ]
        ).to_csv(sub / "nested_pool_folds.csv", index=False)

        summary_rows.append(
            {
                "name": name,
                "k": r["k"],
                "fixed_cv5": r["fixed"]["cv5_acc"],
                "fixed_loo": r["fixed"]["loo_acc"],
                "nested_topk_cv5": r["nested_pool_topk"]["cv5_acc"],
                "nested_topk_loo": r["nested_pool_topk"]["loo_acc"],
                "soft_topk_delta_cv5": r["nested_pool_topk"]["soft_leakage_delta_cv5"],
                "nested_stab_cv5": r["nested_stability"]["cv5_acc"],
                "nested_stab_loo": r["nested_stability"]["loo_acc"],
                "soft_stab_delta_cv5": r["nested_stability"]["soft_leakage_delta_cv5"],
                "soft_stab_delta_loo": r["nested_stability"]["soft_leakage_delta_loo"],
                "apparent": r["bootstrap_632"]["apparent_acc"],
                "acc_632": r["bootstrap_632"]["acc_632"],
                "acc_632plus": r["bootstrap_632"]["acc_632plus"],
                "adv_mean": r["adversarial"]["adversarial_dissimilar"]["test_acc_mean"],
                "rand_mean": r["adversarial"]["random_stratified"]["test_acc_mean"],
                "noise_s1": next(
                    x["cv5_acc_mean"]
                    for x in r["noise_robustness"]
                    if x["noise_sigma_mult"] == 1.0
                ),
                "vote_agree": r["prediction_stability"]["mean_vote_agreement"],
                "oob_maj": r["prediction_stability"]["oob_majority_acc"],
                "early_to_late": r["episode_order_split"]["train_early_test_late"].get(
                    "accuracy"
                ),
                "late_to_early": r["episode_order_split"]["train_late_test_early"].get(
                    "accuracy"
                ),
                "verdict": r["verdict"],
                "features": ",".join(r["features"]),
            }
        )

    # also attach previously computed stable9 extras if present (for side-by-side)
    s9_path = ROOT / "ml" / "outputs" / "stable9_extra_validation" / "stable9_extra_summary.json"
    if s9_path.exists():
        s9 = json.loads(s9_path.read_text(encoding="utf-8"))
        summary_rows.append(
            {
                "name": "stable9",
                "k": 9,
                "fixed_cv5": s9["fixed_stable9"]["cv5_acc"],
                "fixed_loo": s9["fixed_stable9"]["loo_acc"],
                "nested_topk_cv5": np.nan,
                "nested_topk_loo": np.nan,
                "soft_topk_delta_cv5": np.nan,
                "nested_stab_cv5": s9["nested_stability_from_pool40"]["cv5_acc"],
                "nested_stab_loo": s9["nested_stability_from_pool40"]["loo_acc"],
                "soft_stab_delta_cv5": s9["nested_stability_from_pool40"]["soft_leakage_delta_cv5"],
                "soft_stab_delta_loo": s9["nested_stability_from_pool40"]["soft_leakage_delta_loo"],
                "apparent": s9["bootstrap_632"]["apparent_acc"],
                "acc_632": s9["bootstrap_632"]["acc_632"],
                "acc_632plus": s9["bootstrap_632"]["acc_632plus"],
                "adv_mean": s9["adversarial"]["adversarial_dissimilar"]["test_acc_mean"],
                "rand_mean": s9["adversarial"]["random_stratified"]["test_acc_mean"],
                "noise_s1": next(
                    x["cv5_acc_mean"]
                    for x in s9["noise_robustness"]
                    if x["noise_sigma_mult"] == 1.0
                ),
                "vote_agree": s9["prediction_stability"]["mean_vote_agreement"],
                "oob_maj": s9["prediction_stability"]["oob_majority_acc"],
                "early_to_late": s9["episode_order_split"]["train_early_test_late"].get(
                    "accuracy"
                ),
                "late_to_early": s9["episode_order_split"]["train_late_test_early"].get(
                    "accuracy"
                ),
                "verdict": s9["verdict"],
                "features": ",".join(s9["stable9"]),
            }
        )

    cmp = pd.DataFrame(summary_rows)
    cmp.to_csv(OUT / "k4_k5_extra_comparison.csv", index=False)

    # JSON (drop bulky fold lists duplication already in csv)
    def scrub(obj):
        if isinstance(obj, dict):
            return {
                k: scrub(val)
                for k, val in obj.items()
                if k != "fold_features_cv5"
            }
        if isinstance(obj, list):
            return [scrub(x) for x in obj]
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        return obj

    (OUT / "k4_k5_extra_summary.json").write_text(
        json.dumps(scrub(all_results), indent=2), encoding="utf-8"
    )

    # Plot comparison bars
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    labels = cmp["name"].tolist()
    x = np.arange(len(labels))
    axes[0].bar(x - 0.25, cmp["fixed_cv5"], 0.25, label="fixed 5-fold", color="#4C78A8")
    axes[0].bar(x, cmp["nested_stab_cv5"], 0.25, label="nested stability", color="#E45756")
    axes[0].bar(x + 0.25, cmp["nested_topk_cv5"], 0.25, label="nested top-k", color="#F58518")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=15)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].axhline(0.5625, color="gray", ls="--", lw=1)
    axes[0].set_title("Fixed vs nested")
    axes[0].legend(fontsize=7)

    axes[1].bar(x - 0.2, cmp["apparent"], 0.4, label="apparent", color="#F58518")
    axes[1].bar(x + 0.2, cmp["acc_632"], 0.4, label=".632", color="#54A24B")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=15)
    axes[1].set_ylim(0.5, 1.05)
    axes[1].set_title("Bootstrap optimism")
    axes[1].legend(fontsize=7)

    axes[2].bar(x - 0.2, cmp["rand_mean"], 0.4, label="random split", color="#4C78A8")
    axes[2].bar(x + 0.2, cmp["adv_mean"], 0.4, label="adversarial", color="#E45756")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(labels, rotation=15)
    axes[2].set_ylim(0.5, 1.05)
    axes[2].set_title("Split stress")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "k4_k5_extra_comparison.png", dpi=150)
    plt.close(fig)

    # Markdown
    lines = [
        "# Extra validation: k4_uni_lofo & k5_stable_top",
        "",
        "Same stress suite as stable9 (no new episodes).",
        "",
        "## Side-by-side",
        "",
        cmp.drop(columns=["features"]).to_string(index=False, float_format=lambda z: f"{z:.3f}"),
        "",
        "## Feature lists",
        "",
    ]
    for name, feats in SETS.items():
        lines.append(f"- **{name}**: {', '.join(f'`{f}`' for f in feats)}")
        lines.append(f"  - verdict: `{all_results[name]['verdict']}`")
        for n in all_results[name]["notes"]:
            lines.append(f"  - {n}")
    lines.extend(
        [
            "",
            "## Per-set details",
            "",
        ]
    )
    for name, r in all_results.items():
        lines.append(f"### {name}")
        lines.append("")
        lines.append(
            f"- Fixed: 5-fold **{r['fixed']['cv5_acc']:.3f}**, LOO **{r['fixed']['loo_acc']:.3f}**"
        )
        lines.append(
            f"- Nested pool top-{r['k']}: 5-fold **{r['nested_pool_topk']['cv5_acc']:.3f}**, "
            f"LOO **{r['nested_pool_topk']['loo_acc']:.3f}**, "
            f"soft Δ 5fold={r['nested_pool_topk']['soft_leakage_delta_cv5']:.3f}, "
            f"LOO={r['nested_pool_topk']['soft_leakage_delta_loo']:.3f}"
        )
        lines.append(
            f"- Nested stability k={r['k']}: 5-fold **{r['nested_stability']['cv5_acc']:.3f}**, "
            f"LOO **{r['nested_stability']['loo_acc']:.3f}**, "
            f"soft Δ 5fold={r['nested_stability']['soft_leakage_delta_cv5']:.3f}, "
            f"LOO={r['nested_stability']['soft_leakage_delta_loo']:.3f}"
        )
        lines.append(
            f"- .632 / .632+: **{r['bootstrap_632']['acc_632']:.3f}** / "
            f"**{r['bootstrap_632']['acc_632plus']:.3f}** "
            f"(apparent {r['bootstrap_632']['apparent_acc']:.3f})"
        )
        lines.append(
            f"- Adversarial vs random: "
            f"{r['adversarial']['adversarial_dissimilar']['test_acc_mean']:.3f} vs "
            f"{r['adversarial']['random_stratified']['test_acc_mean']:.3f}"
        )
        lines.append(
            f"- Vote agreement / OOB: "
            f"{r['prediction_stability']['mean_vote_agreement']:.3f} / "
            f"{r['prediction_stability']['oob_majority_acc']:.3f}"
        )
        eo = r["episode_order_split"]
        lines.append(
            f"- Episode-order: early→late "
            f"{eo['train_early_test_late'].get('accuracy')}, late→early "
            f"{eo['train_late_test_early'].get('accuracy')}"
        )
        lines.append("")
        lines.append("LOFO:")
        lines.append(pd.DataFrame(r["lofo"]).to_string(index=False))
        lines.append("")

    lines.extend(
        [
            "## Interpretation",
            "",
            "- Nested pool top-k는 shortlist를 **매 fold 재선택**한 하한(고정 리스트 soft leakage 아날로그).",
            "- k5가 k4보다 fixed·.632·adversarial에서 높고 soft Δ가 작으면 **5개가 더 안정**.",
            "- soft Δ가 크고 nested≪fixed이면 shortlist 숫자는 낙관적 → nested/.632를 함께 보고.",
            "",
            "## Artifacts",
            "",
            "- `k4_k5_extra_comparison.csv`",
            "- `k4_k5_extra_summary.json`",
            "- `k4_k5_extra_comparison.png`",
            "- `k4_uni_lofo/`, `k5_stable_top/` per-set tables",
        ]
    )
    (OUT / "k4_k5_extra_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + cmp.drop(columns=["features"]).to_string(index=False), flush=True)
    print(f"\nWrote {OUT / 'k4_k5_extra_report.md'}", flush=True)


if __name__ == "__main__":
    main()
