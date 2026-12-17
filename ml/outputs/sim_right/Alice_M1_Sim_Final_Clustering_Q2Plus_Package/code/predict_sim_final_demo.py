#!/usr/bin/env python3
"""Demo Day Inference CLI for Final Sim Right Pipeline (Original J0/J1/J2 Clustering + Q2_Plus Quality).

Usage:
  python ml/predict_sim_final_demo.py --csv path/to/episode.csv
  python ml/predict_sim_final_demo.py --dir path/to/folder --out demo_results.csv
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

DEFAULT_ART_DIR = ROOT / "ml" / "outputs" / "sim_right" / "Alice_M1_Sim_Final_Clustering_Q2Plus_Package" / "artifacts"

J_LABELS = {
    "J0": "J0_정상·안정동작형",
    "J1": "J1_운반불안정·과닫힘형",
    "J2": "J2_조기이동·고충격개방형",
}


def compute_q2_plus_row(df1: pd.DataFrame, q_cfg: dict) -> dict:
    params = q_cfg["dev35_norm_params"]
    u = {}
    for col, spec in params.items():
        val = float(df1[col].iloc[0])
        if col == "palm_motion_onset_detected":
            u[col] = 1.0 - float(np.clip(val, 0.0, 1.0))
        else:
            raw = float(np.clip((val - spec["q05"]) / max(spec["q95"] - spec["q05"], 1e-6), 0.0, 1.0))
            u[col] = raw if spec["direction"] == "as_is" else (1.0 - raw)

    u_app = u["approach_speed_maxabs"]
    u_k = u["rep_hold_cancel"]
    u_e = u["log_release_trans_energy"]
    u_om = u["novel_omega_place_maxabs"]
    u_rel = 0.65 * u_e + 0.35 * u_om
    u_gc = 0.55 * u["grasp_max_hand_closure"] + 0.45 * u["rep_hold_elbow_wrist"]
    u_onset = 0.50 * u["palm_motion_onset_detected"] + 0.50 * u["palm_motion_onset_relative_to_opening_complete_s"]

    score = 100.0 * (0.20 * u_app + 0.35 * u_k + 0.25 * u_rel + 0.20 * u_gc) * (0.45 + 0.55 * u_onset)
    subs = [
        ("접근과속", 100.0 * u_app),
        ("운반상쇄저하", 100.0 * u_k),
        ("개방충격/회전", 100.0 * u_rel),
        ("파지·협응저하", 100.0 * u_gc),
        ("조기이동개방", 100.0 * u_onset),
    ]
    subs.sort(key=lambda x: x[1])
    return {
        "q2_plus_score": round(score, 2),
        "sub_approach": round(100.0 * u_app, 1),
        "sub_cancel_K": round(100.0 * u_k, 1),
        "sub_release_E_omega": round(100.0 * u_rel, 1),
        "sub_grip_coord": round(100.0 * u_gc, 1),
        "sub_onset_gate": round(100.0 * u_onset, 1),
        "top2_weaknesses": f"{subs[0][0]}({subs[0][1]:.0f}), {subs[1][0]}({subs[1][1]:.0f})",
    }


def predict_joint_cluster(df1: pd.DataFrame, bundle: dict) -> str:
    cols = bundle["cluster_cols"]
    med = np.array(bundle["scaler_med"], dtype=float)
    scale = np.array(bundle["scaler_scale"], dtype=float)
    clip = float(bundle["clip"])
    x = np.array([float(df1[c].iloc[0]) for c in cols], dtype=float)
    z = np.clip((x - med) / scale, -clip, clip)

    best_name, best_dist = "J0", float("inf")
    for cname, cent in bundle["joint_centroids"].items():
        d = float(np.linalg.norm(z - np.array(cent, dtype=float)))
        if d < best_dist:
            best_dist = d
            best_name = cname
    return best_name


def predict_csv(csv_path: Path, bundle: dict, q_cfg: dict) -> dict:
    feats = extract_all_features_for_csv(csv_path)
    df1 = pd.DataFrame([feats])
    df1["log_release_trans_energy"] = np.log1p(np.maximum(df1["rep_release_trans_energy"].to_numpy(float), 0.0))

    jc = predict_joint_cluster(df1, bundle)
    q_res = compute_q2_plus_row(df1, q_cfg)
    return {
        "file": csv_path.name,
        "joint_cluster": jc,
        "cluster_label": J_LABELS[jc],
        **q_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Alice M1 Sim Final Clustering + Q2_Plus Demo CLI")
    ap.add_argument("--csv", type=Path, help="Single episode CSV path")
    ap.add_argument("--dir", type=Path, help="Directory of episode CSVs")
    ap.add_argument("--artifacts", type=Path, default=DEFAULT_ART_DIR, help="Directory containing joblib & json")
    ap.add_argument("--out", type=Path, default=None, help="Optional output CSV path")
    args = ap.parse_args()

    bundle = joblib.load(args.artifacts / "final_clustering_q2plus.joblib")
    q_cfg = json.loads((args.artifacts / "q2_plus_config.json").read_text(encoding="utf-8"))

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
