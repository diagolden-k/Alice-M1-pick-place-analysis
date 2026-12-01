"""Statistical significance analysis for the stable9 feature list.

Success (label=1) vs fail (label=0), N=48.
Per feature:
  - descriptive means / std / median
  - Cohen's d, Hedges' g, point-biserial r
  - Welch t-test, Mann-Whitney U, rank-biserial r
  - bootstrap 95% CI for mean difference and Cohen's d
  - permutation p for mean difference
Family-wise:
  - BH-FDR and Holm on Welch / MW p-values (m=9)
  - also report uncorrected α=0.05 hits
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "outputs" / "stable9_significance"
CACHE = ROOT / "ml" / "outputs" / "augmentation_levels" / "augmented_feature_cache.csv"
STABLE = ROOT / "ml" / "outputs" / "stable_features_tvt" / "stable_feature_list.json"

RANDOM_STATE = 42
N_BOOT = 5000
N_PERM = 5000
ALPHA = 0.05


def bh_fdr(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order]
    adj = np.empty(n, float)
    prev = 1.0
    for i in range(n - 1, -1, -1):
        val = ranked[i] * n / (i + 1)
        prev = min(prev, val)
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
    """a=success, b=fail; pooled SD."""
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return np.nan
    va, vb = a.var(ddof=1), b.var(ddof=1)
    sp = np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / (len(a) + len(b) - 2))
    if sp < 1e-12:
        return 0.0
    return float((a.mean() - b.mean()) / sp)


def hedges_g(d: float, n1: int, n2: int) -> float:
    if not np.isfinite(d):
        return np.nan
    j = 1.0 - 3.0 / (4.0 * (n1 + n2) - 9.0)
    return float(d * j)


def rank_biserial_from_mw(U: float, n1: int, n2: int) -> float:
    # common-language related: r = 1 - 2U/(n1 n2) with U favoring group1? 
    # Use effect size for success vs fail with U = mannwhitney(success, fail)
    return float(1.0 - (2.0 * U) / (n1 * n2))


def analyze_feature(x: np.ndarray, y: np.ndarray, rng: np.random.Generator) -> dict:
    xs = x[y == 1]
    xf = x[y == 0]
    xs = xs[np.isfinite(xs)]
    xf = xf[np.isfinite(xf)]
    n_s, n_f = len(xs), len(xf)

    # descriptives
    row = {
        "n_success": n_s,
        "n_fail": n_f,
        "mean_success": float(xs.mean()),
        "mean_fail": float(xf.mean()),
        "std_success": float(xs.std(ddof=1)),
        "std_fail": float(xf.std(ddof=1)),
        "median_success": float(np.median(xs)),
        "median_fail": float(np.median(xf)),
        "diff_mean": float(xs.mean() - xf.mean()),
    }

    # effect sizes
    d = cohens_d(xs, xf)
    row["cohens_d"] = d
    row["hedges_g"] = hedges_g(d, n_s, n_f)
    # point-biserial = Pearson(x, y)
    x_all = x[np.isfinite(x)]
    y_all = y[np.isfinite(x)]
    if len(x_all) > 2 and y_all.std() > 0 and x_all.std() > 0:
        row["point_biserial_r"] = float(np.corrcoef(x_all, y_all)[0, 1])
    else:
        row["point_biserial_r"] = np.nan

    # Welch
    t, p_t = stats.ttest_ind(xs, xf, equal_var=False)
    row["welch_t"] = float(t)
    row["welch_p"] = float(p_t)

    # Mann-Whitney (two-sided)
    U, p_mw = stats.mannwhitneyu(xs, xf, alternative="two-sided")
    row["mannwhitney_U"] = float(U)
    row["mannwhitney_p"] = float(p_mw)
    row["rank_biserial_r"] = rank_biserial_from_mw(U, n_s, n_f)

    # Shapiro normality (informational; N small)
    if n_s >= 3:
        row["shapiro_p_success"] = float(stats.shapiro(xs).pvalue)
    else:
        row["shapiro_p_success"] = np.nan
    if n_f >= 3:
        row["shapiro_p_fail"] = float(stats.shapiro(xf).pvalue)
    else:
        row["shapiro_p_fail"] = np.nan

    # Levene variance equality
    row["levene_p"] = float(stats.levene(xs, xf).pvalue)

    # bootstrap CI for mean diff and d
    boot_diff = []
    boot_d = []
    for _ in range(N_BOOT):
        bs = xs[rng.integers(0, n_s, n_s)]
        bf = xf[rng.integers(0, n_f, n_f)]
        boot_diff.append(bs.mean() - bf.mean())
        boot_d.append(cohens_d(bs, bf))
    boot_diff = np.asarray(boot_diff)
    boot_d = np.asarray(boot_d)
    row["diff_ci95_lo"] = float(np.quantile(boot_diff, 0.025))
    row["diff_ci95_hi"] = float(np.quantile(boot_diff, 0.975))
    row["d_ci95_lo"] = float(np.quantile(boot_d, 0.025))
    row["d_ci95_hi"] = float(np.quantile(boot_d, 0.975))

    # permutation p for |mean diff|
    obs = abs(xs.mean() - xf.mean())
    xcat = np.concatenate([xs, xf])
    labels = np.array([1] * n_s + [0] * n_f)
    cnt = 0
    for _ in range(N_PERM):
        rng.shuffle(labels)
        dlt = abs(xcat[labels == 1].mean() - xcat[labels == 0].mean())
        if dlt >= obs - 1e-15:
            cnt += 1
    row["perm_p_mean_diff"] = float((1 + cnt) / (1 + N_PERM))

    return row


def stars(p: float) -> str:
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return "ns"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    feats = json.loads(STABLE.read_text(encoding="utf-8"))["features"]
    raw = pd.read_csv(CACHE)
    df = raw[raw["is_synthetic"] == 0].sort_values("episode").reset_index(drop=True)
    y = df["label"].to_numpy(int)
    missing = [f for f in feats if f not in df.columns]
    if missing:
        raise RuntimeError(f"Missing features: {missing}")

    print(f"N={len(y)} success={(y==1).sum()} fail={(y==0).sum()}", flush=True)
    print(f"features={feats}", flush=True)

    rng = np.random.default_rng(RANDOM_STATE)
    rows = []
    for f in feats:
        print(f"  analyzing {f} ...", flush=True)
        r = analyze_feature(df[f].to_numpy(float), y, rng)
        r["feature"] = f
        rows.append(r)

    tab = pd.DataFrame(rows)
    # multiple testing on the 9-feature family
    tab["welch_p_fdr"] = bh_fdr(tab["welch_p"].to_numpy())
    tab["welch_p_holm"] = holm(tab["welch_p"].to_numpy())
    tab["mannwhitney_p_fdr"] = bh_fdr(tab["mannwhitney_p"].to_numpy())
    tab["mannwhitney_p_holm"] = holm(tab["mannwhitney_p"].to_numpy())
    tab["perm_p_fdr"] = bh_fdr(tab["perm_p_mean_diff"].to_numpy())
    tab["perm_p_holm"] = holm(tab["perm_p_mean_diff"].to_numpy())

    tab["sig_welch_raw"] = tab["welch_p"] < ALPHA
    tab["sig_welch_fdr"] = tab["welch_p_fdr"] < ALPHA
    tab["sig_welch_holm"] = tab["welch_p_holm"] < ALPHA
    tab["sig_mw_raw"] = tab["mannwhitney_p"] < ALPHA
    tab["sig_mw_fdr"] = tab["mannwhitney_p_fdr"] < ALPHA
    tab["sig_mw_holm"] = tab["mannwhitney_p_holm"] < ALPHA
    tab["sig_perm_raw"] = tab["perm_p_mean_diff"] < ALPHA
    tab["sig_perm_fdr"] = tab["perm_p_fdr"] < ALPHA

    tab["abs_d"] = tab["cohens_d"].abs()
    tab = tab.sort_values("abs_d", ascending=False)
    # column order
    cols = [
        "feature",
        "mean_success",
        "mean_fail",
        "diff_mean",
        "diff_ci95_lo",
        "diff_ci95_hi",
        "cohens_d",
        "d_ci95_lo",
        "d_ci95_hi",
        "hedges_g",
        "point_biserial_r",
        "rank_biserial_r",
        "welch_t",
        "welch_p",
        "welch_p_fdr",
        "welch_p_holm",
        "mannwhitney_U",
        "mannwhitney_p",
        "mannwhitney_p_fdr",
        "mannwhitney_p_holm",
        "perm_p_mean_diff",
        "perm_p_fdr",
        "perm_p_holm",
        "sig_welch_raw",
        "sig_welch_fdr",
        "sig_welch_holm",
        "sig_mw_raw",
        "sig_mw_fdr",
        "sig_mw_holm",
        "sig_perm_raw",
        "sig_perm_fdr",
        "shapiro_p_success",
        "shapiro_p_fail",
        "levene_p",
        "std_success",
        "std_fail",
        "median_success",
        "median_fail",
        "n_success",
        "n_fail",
        "abs_d",
    ]
    tab = tab[cols]
    tab.to_csv(OUT / "stable9_significance.csv", index=False)

    summary = {
        "n_episodes": int(len(y)),
        "n_success": int((y == 1).sum()),
        "n_fail": int((y == 0).sum()),
        "alpha": ALPHA,
        "n_features_tested": len(feats),
        "features": feats,
        "counts": {
            "welch_raw_sig": int(tab["sig_welch_raw"].sum()),
            "welch_fdr_sig": int(tab["sig_welch_fdr"].sum()),
            "welch_holm_sig": int(tab["sig_welch_holm"].sum()),
            "mw_raw_sig": int(tab["sig_mw_raw"].sum()),
            "mw_fdr_sig": int(tab["sig_mw_fdr"].sum()),
            "mw_holm_sig": int(tab["sig_mw_holm"].sum()),
            "perm_raw_sig": int(tab["sig_perm_raw"].sum()),
            "perm_fdr_sig": int(tab["sig_perm_fdr"].sum()),
        },
        "significant_welch_fdr": tab.loc[tab["sig_welch_fdr"], "feature"].tolist(),
        "significant_mw_fdr": tab.loc[tab["sig_mw_fdr"], "feature"].tolist(),
        "significant_perm_fdr": tab.loc[tab["sig_perm_fdr"], "feature"].tolist(),
        "significant_welch_raw": tab.loc[tab["sig_welch_raw"], "feature"].tolist(),
        "significant_mw_raw": tab.loc[tab["sig_mw_raw"], "feature"].tolist(),
        "note": (
            "Family size m=9 (stable9 only). Full 267-feature FDR is stricter; "
            "here FDR/Holm are within the 9-feature family. N=48 limits power."
        ),
        "rows": tab.to_dict(orient="records"),
    }
    (OUT / "stable9_significance_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # plot: |d| with significance markers
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_df = tab.sort_values("abs_d")
    colors = [
        "#54A24B" if s else ("#F58518" if raw else "#E45756")
        for s, raw in zip(plot_df["sig_welch_fdr"], plot_df["sig_welch_raw"])
    ]
    axes[0].barh(plot_df["feature"], plot_df["abs_d"], color=colors)
    axes[0].axvline(0.8, color="gray", ls="--", lw=1, label="|d|=0.8 large")
    axes[0].axvline(0.5, color="gray", ls=":", lw=1, label="|d|=0.5 medium")
    axes[0].set_xlabel("|Cohen's d|")
    axes[0].set_title("Effect size (green=FDR<.05, orange=raw only)")
    axes[0].legend(fontsize=7, loc="lower right")

    # -log10 p FDR
    ypos = np.arange(len(plot_df))
    axes[1].barh(
        ypos - 0.2,
        -np.log10(plot_df["welch_p_fdr"].clip(lower=1e-8)),
        0.4,
        label="Welch FDR",
        color="#4C78A8",
    )
    axes[1].barh(
        ypos + 0.2,
        -np.log10(plot_df["mannwhitney_p_fdr"].clip(lower=1e-8)),
        0.4,
        label="MW FDR",
        color="#54A24B",
    )
    axes[1].axvline(-np.log10(ALPHA), color="red", ls="--", lw=1, label="FDR=0.05")
    axes[1].set_yticks(ypos)
    axes[1].set_yticklabels(plot_df["feature"])
    axes[1].set_xlabel(r"$-\log_{10}(p_{FDR})$")
    axes[1].set_title("Multiple-testing adjusted p (m=9)")
    axes[1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "stable9_significance.png", dpi=150)
    plt.close(fig)

    # forest-like mean diff CI
    fig, ax = plt.subplots(figsize=(8, 5))
    pdf = tab.sort_values("diff_mean")
    ax.errorbar(
        pdf["diff_mean"],
        np.arange(len(pdf)),
        xerr=[
            pdf["diff_mean"] - pdf["diff_ci95_lo"],
            pdf["diff_ci95_hi"] - pdf["diff_mean"],
        ],
        fmt="o",
        color="#4C78A8",
        capsize=3,
    )
    ax.axvline(0, color="black", lw=1)
    ax.set_yticks(np.arange(len(pdf)))
    ax.set_yticklabels(pdf["feature"])
    ax.set_xlabel("mean(success) − mean(fail) with 95% bootstrap CI")
    ax.set_title("Stable9 mean differences")
    fig.tight_layout()
    fig.savefig(OUT / "stable9_meandiff_forest.png", dpi=150)
    plt.close(fig)

    # markdown report
    show = tab[
        [
            "feature",
            "mean_success",
            "mean_fail",
            "cohens_d",
            "point_biserial_r",
            "welch_p",
            "welch_p_fdr",
            "welch_p_holm",
            "mannwhitney_p",
            "mannwhitney_p_fdr",
            "perm_p_mean_diff",
            "perm_p_fdr",
            "sig_welch_raw",
            "sig_welch_fdr",
            "sig_mw_fdr",
        ]
    ].copy()
    show["welch"] = show["welch_p"].map(lambda p: f"{p:.4f}{stars(p)}")
    show["welch_fdr"] = show["welch_p_fdr"].map(lambda p: f"{p:.4f}{stars(p)}")
    show["mw_fdr"] = show["mannwhitney_p_fdr"].map(lambda p: f"{p:.4f}{stars(p)}")
    show["perm_fdr"] = show["perm_p_fdr"].map(lambda p: f"{p:.4f}{stars(p)}")

    lines = [
        "# Stable9 statistical significance (success vs fail)",
        "",
        f"N={len(y)} (success={(y==1).sum()}, fail={(y==0).sum()}). Family size **m=9**.",
        "Tests: Welch t, Mann–Whitney U, permutation mean-diff; BH-FDR & Holm within the 9 features.",
        "Bootstrap B=5000 for mean-diff / Cohen's d CIs; permutation n=5000.",
        "",
        "## Headline counts (α=0.05)",
        "",
        f"- Welch raw / FDR / Holm: "
        f"**{summary['counts']['welch_raw_sig']}** / "
        f"**{summary['counts']['welch_fdr_sig']}** / "
        f"**{summary['counts']['welch_holm_sig']}**",
        f"- Mann–Whitney raw / FDR / Holm: "
        f"**{summary['counts']['mw_raw_sig']}** / "
        f"**{summary['counts']['mw_fdr_sig']}** / "
        f"**{summary['counts']['mw_holm_sig']}**",
        f"- Permutation raw / FDR: "
        f"**{summary['counts']['perm_raw_sig']}** / "
        f"**{summary['counts']['perm_fdr_sig']}**",
        "",
        f"- Significant @ Welch FDR: {summary['significant_welch_fdr']}",
        f"- Significant @ MW FDR: {summary['significant_mw_fdr']}",
        f"- Significant @ Welch raw only: "
        f"{sorted(set(summary['significant_welch_raw']) - set(summary['significant_welch_fdr']))}",
        "",
        "## Per-feature table (sorted by |d|)",
        "",
        tab[
            [
                "feature",
                "mean_success",
                "mean_fail",
                "diff_mean",
                "cohens_d",
                "point_biserial_r",
                "welch_p",
                "welch_p_fdr",
                "mannwhitney_p_fdr",
                "perm_p_fdr",
                "sig_welch_fdr",
                "sig_mw_fdr",
            ]
        ].to_string(index=False, float_format=lambda v: f"{v:.4f}"),
        "",
        "## Interpretation",
        "",
        "- **Uncorrected (raw p<.05):** most/all stable9 features look significant — expected after selecting them for association.",
        "- **Within-family FDR (m=9):** the honest question for this shortlist; count above is the key.",
        "- **Full-library FDR (m≈267)** would be much stricter (earlier analysis: 0 features @ FDR0.05).",
        "- Effect sizes: |d|≳0.8 ≈ large; several stable9 features are in that range.",
        "- Normality/Levene p-values are diagnostic; prefer MW/permutation when Shapiro fails.",
        "- Selection caveat: features were chosen with label-aware stability on the same 48 episodes → p-values are **optimistic** vs a pre-specified list.",
        "",
        "## Artifacts",
        "",
        "- `stable9_significance.csv`",
        "- `stable9_significance_summary.json`",
        "- `stable9_significance.png`",
        "- `stable9_meandiff_forest.png`",
    ]
    (OUT / "stable9_significance_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n" + tab[["feature", "cohens_d", "welch_p", "welch_p_fdr", "mannwhitney_p_fdr", "sig_welch_fdr", "sig_mw_fdr"]].to_string(index=False))
    print("\nCounts:", summary["counts"])
    print(f"Wrote {OUT / 'stable9_significance_report.md'}")


if __name__ == "__main__":
    main()
