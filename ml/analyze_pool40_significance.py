"""Statistical significance within physics pool40 (family size m=40).

Recomputes Welch / Mann-Whitney / permutation tests for all pool40 features
and applies BH-FDR + Holm across the 40 tests. Reports how stable9 and k5
shortlists survive under this stricter family correction.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "outputs" / "pool40_significance"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
POOLS = ROOT / "ml" / "outputs" / "expanded_physics_pool" / "pool_definitions.json"
STABLE = ROOT / "ml" / "outputs" / "stable_features_tvt" / "stable_feature_list.json"

K5 = [
    "carry_right_vy_mean",
    "approach_speed_maxabs",
    "approach_track_err_std",
    "lift_closure_std",
    "prop_retreat_burst_speed",
]
ALPHA = 0.05
N_PERM = 2000
RANDOM_STATE = 42


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        prev = min(prev, ranked[i] * n / (i + 1))
        adj[i] = prev
    out = np.empty(n, float)
    out[order] = np.clip(adj, 0, 1)
    return out


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, float)
    prev = 0.0
    for i, pv in enumerate(ranked):
        val = max(prev, (n - i) * pv)
        adj[i] = min(val, 1.0)
        prev = adj[i]
    out = np.empty(n, float)
    out[order] = adj
    return out


def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sp = np.sqrt(
        ((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1))
        / (len(a) + len(b) - 2)
    )
    return 0.0 if sp < 1e-12 else float((a.mean() - b.mean()) / sp)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pools = json.loads(POOLS.read_text(encoding="utf-8"))
    stable9 = json.loads(STABLE.read_text(encoding="utf-8"))["features"]
    pool40 = pools["pool40"]
    raw = pd.read_csv(CACHE)
    df = raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    y = df["label"].to_numpy(int)
    rng = np.random.default_rng(RANDOM_STATE)

    print(f"N={len(y)} pool40={len(pool40)}", flush=True)
    rows = []
    for i, f in enumerate(pool40):
        x = df[f].to_numpy(float)
        xs, xf = x[y == 1], x[y == 0]
        xs, xf = xs[np.isfinite(xs)], xf[np.isfinite(xf)]
        d = cohens_d(xs, xf)
        t, p_t = stats.ttest_ind(xs, xf, equal_var=False)
        U, p_mw = stats.mannwhitneyu(xs, xf, alternative="two-sided")
        obs = abs(xs.mean() - xf.mean())
        xcat = np.concatenate([xs, xf])
        lab = np.array([1] * len(xs) + [0] * len(xf))
        cnt = 0
        for _ in range(N_PERM):
            rng.shuffle(lab)
            if abs(xcat[lab == 1].mean() - xcat[lab == 0].mean()) >= obs - 1e-15:
                cnt += 1
        m = np.isfinite(x)
        r = float(np.corrcoef(x[m], y[m])[0, 1]) if m.sum() > 2 else float("nan")
        rows.append(
            {
                "feature": f,
                "in_stable9": f in stable9,
                "in_k5": f in K5,
                "mean_success": float(xs.mean()),
                "mean_fail": float(xf.mean()),
                "diff_mean": float(xs.mean() - xf.mean()),
                "cohens_d": d,
                "abs_d": abs(d),
                "point_biserial_r": r,
                "welch_t": float(t),
                "welch_p": float(p_t),
                "mannwhitney_U": float(U),
                "mannwhitney_p": float(p_mw),
                "perm_p": float((1 + cnt) / (1 + N_PERM)),
            }
        )
        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{len(pool40)}", flush=True)

    tab = pd.DataFrame(rows)
    tab["welch_p_fdr"] = bh_fdr(tab["welch_p"].to_numpy())
    tab["welch_p_holm"] = holm(tab["welch_p"].to_numpy())
    tab["mw_p_fdr"] = bh_fdr(tab["mannwhitney_p"].to_numpy())
    tab["mw_p_holm"] = holm(tab["mannwhitney_p"].to_numpy())
    tab["perm_p_fdr"] = bh_fdr(tab["perm_p"].to_numpy())
    tab["sig_welch_raw"] = tab["welch_p"] < ALPHA
    tab["sig_welch_fdr"] = tab["welch_p_fdr"] < ALPHA
    tab["sig_welch_holm"] = tab["welch_p_holm"] < ALPHA
    tab["sig_mw_raw"] = tab["mannwhitney_p"] < ALPHA
    tab["sig_mw_fdr"] = tab["mw_p_fdr"] < ALPHA
    tab["sig_mw_holm"] = tab["mw_p_holm"] < ALPHA
    tab["sig_perm_raw"] = tab["perm_p"] < ALPHA
    tab["sig_perm_fdr"] = tab["perm_p_fdr"] < ALPHA
    tab = tab.sort_values("abs_d", ascending=False)
    tab.to_csv(OUT / "pool40_significance.csv", index=False)

    s9 = tab[tab["in_stable9"]].sort_values("abs_d", ascending=False)
    k5 = tab[tab["in_k5"]].sort_values("abs_d", ascending=False)
    sig_fdr = tab[tab["sig_welch_fdr"]].sort_values("welch_p_fdr")

    summary = {
        "m": 40,
        "alpha": ALPHA,
        "n": int(len(y)),
        "counts_pool40": {
            "welch_raw": int(tab["sig_welch_raw"].sum()),
            "welch_fdr": int(tab["sig_welch_fdr"].sum()),
            "welch_holm": int(tab["sig_welch_holm"].sum()),
            "mw_raw": int(tab["sig_mw_raw"].sum()),
            "mw_fdr": int(tab["sig_mw_fdr"].sum()),
            "mw_holm": int(tab["sig_mw_holm"].sum()),
            "perm_raw": int(tab["sig_perm_raw"].sum()),
            "perm_fdr": int(tab["sig_perm_fdr"].sum()),
        },
        "significant_welch_fdr_features": sig_fdr["feature"].tolist(),
        "stable9_fdr_pass": s9.loc[s9["sig_welch_fdr"], "feature"].tolist(),
        "stable9_holm_pass": s9.loc[s9["sig_welch_holm"], "feature"].tolist(),
        "k5_fdr_pass": k5.loc[k5["sig_welch_fdr"], "feature"].tolist(),
        "k5_holm_pass": k5.loc[k5["sig_welch_holm"], "feature"].tolist(),
        "stable9_under_m40": s9[
            [
                "feature",
                "cohens_d",
                "welch_p",
                "welch_p_fdr",
                "welch_p_holm",
                "mw_p_fdr",
                "perm_p_fdr",
                "sig_welch_fdr",
                "sig_welch_holm",
                "sig_mw_fdr",
            ]
        ].to_dict("records"),
        "k5_under_m40": k5[
            [
                "feature",
                "cohens_d",
                "welch_p",
                "welch_p_fdr",
                "welch_p_holm",
                "mw_p_fdr",
                "perm_p_fdr",
                "sig_welch_fdr",
                "sig_welch_holm",
                "sig_mw_fdr",
            ]
        ].to_dict("records"),
        "note": "Family size m=40 = physics pool40.",
    }
    (OUT / "pool40_significance_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    top = tab.head(15).sort_values("abs_d")
    colors = [
        "#54A24B" if f else ("#F58518" if r else "#9E9E9E")
        for f, r in zip(top["sig_welch_fdr"], top["sig_welch_raw"])
    ]
    axes[0].barh(top["feature"], top["abs_d"], color=colors)
    axes[0].axvline(0.8, color="gray", ls="--", lw=1)
    axes[0].set_xlabel("|Cohen's d|")
    axes[0].set_title("pool40 top-|d| (green=FDR<.05 @ m=40)")

    s9_fdr9 = bh_fdr(s9["welch_p"].to_numpy())
    ypos = np.arange(len(s9))
    axes[1].barh(
        ypos - 0.2,
        -np.log10(s9["welch_p_fdr"].clip(lower=1e-8)),
        0.4,
        label="FDR m=40",
        color="#4C78A8",
    )
    axes[1].barh(
        ypos + 0.2,
        -np.log10(np.clip(s9_fdr9, 1e-8, None)),
        0.4,
        label="FDR m=9",
        color="#54A24B",
    )
    axes[1].axvline(-np.log10(ALPHA), color="red", ls="--", lw=1)
    axes[1].set_yticks(ypos)
    axes[1].set_yticklabels(s9["feature"])
    axes[1].set_xlabel(r"$-\log_{10}(p_{FDR})$")
    axes[1].set_title("stable9: FDR under m=40 vs m=9")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "pool40_significance.png", dpi=150)
    plt.close(fig)

    lines = [
        "# pool40 statistical significance (m=40)",
        "",
        f"N={len(y)} (success={(y==1).sum()}, fail={(y==0).sum()}). Family = physics **pool40**.",
        "Correction: BH-FDR & Holm across **40** tests.",
        "",
        "## Counts @ α=0.05",
        "",
        f"- Welch raw/FDR/Holm: **{summary['counts_pool40']['welch_raw']}** / "
        f"**{summary['counts_pool40']['welch_fdr']}** / **{summary['counts_pool40']['welch_holm']}**",
        f"- MW raw/FDR/Holm: **{summary['counts_pool40']['mw_raw']}** / "
        f"**{summary['counts_pool40']['mw_fdr']}** / **{summary['counts_pool40']['mw_holm']}**",
        f"- Perm raw/FDR: **{summary['counts_pool40']['perm_raw']}** / "
        f"**{summary['counts_pool40']['perm_fdr']}**",
        "",
        "### Welch FDR significant features",
        "",
        sig_fdr[
            ["feature", "cohens_d", "welch_p", "welch_p_fdr", "in_stable9", "in_k5"]
        ].to_string(index=False),
        "",
        "## stable9 under m=40 FDR/Holm",
        "",
        s9[
            [
                "feature",
                "cohens_d",
                "welch_p",
                "welch_p_fdr",
                "welch_p_holm",
                "mw_p_fdr",
                "perm_p_fdr",
                "sig_welch_fdr",
                "sig_welch_holm",
                "sig_mw_fdr",
            ]
        ].to_string(index=False),
        "",
        f"- stable9 Welch FDR pass: {summary['stable9_fdr_pass']}",
        f"- stable9 Welch Holm pass: {summary['stable9_holm_pass']}",
        "",
        "## k5 under m=40",
        "",
        k5[
            [
                "feature",
                "cohens_d",
                "welch_p",
                "welch_p_fdr",
                "welch_p_holm",
                "mw_p_fdr",
                "sig_welch_fdr",
                "sig_welch_holm",
                "sig_mw_fdr",
            ]
        ].to_string(index=False),
        "",
        f"- k5 Welch FDR pass: {summary['k5_fdr_pass']}",
        f"- k5 Welch Holm pass: {summary['k5_holm_pass']}",
        "",
        "## Interpretation",
        "",
        "- m=40 is appropriate if the candidate set is physics pool40.",
        "- FDR(m=40) is stricter than FDR(m=9) but much milder than full-library (~267).",
        "- Holm is conservative here (few survivors); FDR is the more common discovery threshold.",
        "",
        "## Artifacts",
        "",
        "- `pool40_significance.csv`",
        "- `pool40_significance_summary.json`",
        "- `pool40_significance.png`",
    ]
    (OUT / "pool40_significance_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("counts", summary["counts_pool40"])
    print("stable9 FDR pass", summary["stable9_fdr_pass"])
    print("stable9 Holm pass", summary["stable9_holm_pass"])
    print("k5 FDR pass", summary["k5_fdr_pass"])
    print("k5 Holm pass", summary["k5_holm_pass"])
    print(f"Wrote {OUT / 'pool40_significance_report.md'}")


if __name__ == "__main__":
    main()
