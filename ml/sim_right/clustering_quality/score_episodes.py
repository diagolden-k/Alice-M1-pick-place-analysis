#!/usr/bin/env python3
"""Demo Day inference CLI: assign clusters (J0/J1/J2) & compute Quality Scores on CSVs.

Usage:
  python ml/sim_right/clustering_quality/score_episodes.py --input <csv_or_dir> --output results.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[2]
sys.path.insert(0, str(ROOT / "ml"))
sys.path.insert(0, str(THIS_DIR))

from cluster_model import predict_clusters  # noqa: E402
from evaluate_sim_right_improvements import extract_all_features_for_csv  # noqa: E402
from quality_metric import compute_quality_scores, load_quality_config  # noqa: E402

ART_DIR = THIS_DIR / "artifacts"


def collect_csvs(target: Path) -> list[Path]:
    if target.is_file():
        return [target]
    if target.is_dir():
        files = sorted(
            p for p in target.rglob("*.csv")
            if not p.name.startswith("._") and "manifest" not in p.name.lower()
        )
        return files
    raise FileNotFoundError(f"Input not found: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score 2nd Sim episodes (Clustering + Quality Metric)")
    parser.add_argument("--input", type=Path, required=True, help="CSV file or folder containing episode CSVs")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "ml" / "outputs" / "sim_right" / "quality" / "demo_scored_episodes.csv",
        help="Output CSV path",
    )
    args = parser.parse_args()

    cluster_cfg = json.loads((ART_DIR / "clustering_model.json").read_text(encoding="utf-8"))
    quality_cfg = load_quality_config(ART_DIR / "quality_config.json")

    csvs = collect_csvs(args.input)
    if not csvs:
        raise RuntimeError(f"No episode CSVs found under {args.input}")

    rows = []
    for p in csvs:
        feats = extract_all_features_for_csv(p)
        feats["file"] = str(p.name)
        feats["log_release_trans_energy"] = float(np.log1p(max(feats["rep_release_trans_energy"], 0.0)))
        rows.append(feats)

    df_feat = pd.DataFrame(rows)
    cl_df = predict_clusters(df_feat, cluster_cfg)
    q_df = compute_quality_scores(df_feat, quality_cfg, cluster_soft_score=cl_df["cluster_soft_score"].to_numpy(float))

    out_df = pd.concat([df_feat[["file"]], cl_df, q_df], axis=1)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.output, index=False, encoding="utf-8-sig")
    print(f"Scored {len(out_df)} episodes -> {args.output}")
    print(out_df[["file", "cluster_id", "QC2_soft_blend", "Q1_base", "sub_onset_35", "sub_cancel_K_30", "sub_energy_E_20"]].to_string(index=False))


if __name__ == "__main__":
    main()
