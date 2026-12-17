#!/usr/bin/env python3
"""Demo Day Inference CLI for V2 Phase-4 Clustering & Quality Metric (Sim Right).

Usage:
  python ml/predict_sim_v2_demo.py --csv path/to/episode.csv
  python ml/predict_sim_v2_demo.py --dir path/to/folder_of_csvs --out results.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ml"))

from evaluate_sim_right_improvements import extract_all_features_for_csv  # noqa: E402
from run_sim_right_v2_clustering_quality import (  # noqa: E402
    build_phase4_matrix,
    compute_all_quality_scores,
    diagnose_weaknesses,
)

DEFAULT_ART_DIR = ROOT / "ml" / "outputs" / "sim_right" / "v2_comparison"

V4_LABELS = {
    0: "V0_안정접근·정석파지형",
    1: "V1_보통·경계동작형",
    2: "V2_운반·파지불안정형",
    3: "V3_과속접근·고충격개방형",
}


def predict_csv(csv_path: Path, bundle: dict, q_cfg: dict) -> dict:
    feats = extract_all_features_for_csv(csv_path)
    df1 = pd.DataFrame([feats])
    df1["log_release_trans_energy"] = np.log1p(np.maximum(df1["rep_release_trans_energy"].to_numpy(float), 0.0))

    params = q_cfg["dev35_norm_params"]
    X_p4 = build_phase4_matrix(df1, params)

    raw_c = int(bundle["km4_all"].predict(X_p4)[0])
    v_idx = int(bundle["map_k4_all"][raw_c])
    scores = compute_all_quality_scores(df1, params).iloc[0]

    return {
        "file": csv_path.name,
        "v2_cluster_k4": f"V{v_idx}",
        "cluster_label": V4_LABELS[v_idx],
        "quality_score": round(float(scores["V2_Phase4_Mult"]), 2),
        "sub_approach": round(float(scores["sub_approach"]), 1),
        "sub_carry": round(float(scores["sub_carry"]), 1),
        "sub_grasp": round(float(scores["sub_grasp"]), 1),
        "sub_release_phys": round(float(scores["sub_release_phys"]), 1),
        "sub_onset_gate": round(float(scores["sub_onset_gate"]), 1),
        "top2_weaknesses": diagnose_weaknesses(scores),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Alice M1 Sim V2 Clustering & Quality Demo CLI")
    ap.add_argument("--csv", type=Path, help="Single episode CSV path")
    ap.add_argument("--dir", type=Path, help="Directory of episode CSVs")
    ap.add_argument("--artifacts", type=Path, default=DEFAULT_ART_DIR, help="Directory containing joblib & json")
    ap.add_argument("--out", type=Path, default=None, help="Optional output CSV path")
    args = ap.parse_args()

    bundle = joblib.load(args.artifacts / "v2_clustering_model.joblib")
    q_cfg = json.loads((args.artifacts / "v2_quality_config.json").read_text(encoding="utf-8"))

    targets: list[Path] = []
    if args.csv:
        targets.append(args.csv)
    if args.dir:
        targets.extend(sorted(p for p in args.dir.rglob("*.csv") if not p.name.startswith("._")))
    if not targets:
        ap.error("Provide --csv or --dir")

    rows = [predict_csv(p, bundle, q_cfg) for p in targets]
    res = pd.DataFrame(rows)
    print(res.to_string(index=False))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        res.to_csv(args.out, index=False, encoding="utf-8-sig")
        print(f"\nSaved predictions to {args.out}")


if __name__ == "__main__":
    main()
