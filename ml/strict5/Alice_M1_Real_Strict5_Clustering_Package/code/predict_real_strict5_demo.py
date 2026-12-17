#!/usr/bin/env python3
"""Demo inference CLI for Alice M1 Real (Left Arm) Strict5 Clustering & Quality Score."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "viz"))
sys.path.insert(0, str(ROOT / "ml"))

from build_novel_physics_features import angular_velocity, closure_thresholds, phase_mask, rot_to_tilt  # noqa: E402
from build_phase_features import aggregate_episode_features, derivatives, episode_kinematics  # noqa: E402
from alice_arm_fk import arm_chain, forward_kinematics_palm_pose, hand_closure  # noqa: E402
from dataset_io import hand_cols, joint_cols, load_episode  # noqa: E402
from phases import estimate_phases  # noqa: E402


def extract_strict5_from_csv(csv_path: Path) -> dict[str, float]:
    df = load_episode(csv_path, source="state", stride=1)
    kin = episode_kinematics(df, source="state", side="left")
    ep_feats = aggregate_episode_features(kin, label=-1, episode=-1)

    # Novel features needed for Strict5
    t = kin["t"]
    palms = kin["palm"]
    closure = kin["closure"]
    phases = list(kin["phases"])
    chain = arm_chain("left")
    q = df[joint_cols("state", "l")].to_numpy(float)
    hand = df[hand_cols("state", "l")].to_numpy(float)

    R = np.zeros((len(df), 3, 3), float)
    for i, qi in enumerate(q):
        _, Ri = forward_kinematics_palm_pose(chain, qi)
        R[i] = Ri
    wmag = np.linalg.norm(angular_velocity(R, t), axis=1)

    thr_lo, thr_hi = closure_thresholds(closure)
    release_i = len(df) - 1
    closed_seen = False
    for i in range(len(closure)):
        if closure[i] >= thr_hi:
            closed_seen = True
        if closed_seen and closure[i] <= thr_lo:
            release_i = i
            break

    m_grasp = phase_mask(phases, "grasp")
    m_lift = phase_mask(phases, "lift")
    fingers = np.abs(hand[:, :4])
    finger_std = np.std(fingers, axis=1)
    mm = m_grasp | m_lift
    finger_sync = float(np.mean(finger_std[mm])) if mm.any() else float("nan")

    if m_lift.any() and np.sum(m_lift) >= 3:
        cl_lift = closure[m_lift]
        lift_slope = float(np.polyfit(np.arange(len(cl_lift)), cl_lift, 1)[0])
    else:
        lift_slope = float("nan")

    post = slice(release_i, min(len(df), release_i + 12))
    omega_max = float(np.max(wmag[post]))

    return {
        "approach_track_err_std": float(ep_feats["approach_track_err_std"]),
        "novel_finger_sync_at_grasplift_mean": finger_sync,
        "novel_lift_closure_slope": lift_slope,
        "novel_post_release_omega_max": omega_max,
        "carry_right_vy_mean": float(ep_feats["carry_right_vy_mean"]),
    }


def score_and_assign(feats: dict[str, float], bundle: dict, qcfg: dict) -> dict:
    feat_names = bundle["features"]
    x = np.array([[feats[f] for f in feat_names]], dtype=float)
    z = bundle["scaler"].transform(bundle["imputer"].transform(x))[0]

    # Nearest centroid in standardized Strict5 space
    best_c, best_dist = None, float("inf")
    for cid, cent in bundle["centroids"].items():
        d = float(np.linalg.norm(z - cent))
        if d < best_dist:
            best_dist = d
            best_c = cid

    # Compute Strict5_Q
    total_q = 0.0
    sub_scores = []
    for f in feat_names:
        b = qcfg["bounds"][f]
        span = max(b["q95"] - b["q05"], 1e-9)
        val = feats[f]
        if not np.isfinite(val):
            u = 0.5
        elif b["dir"] == "higher_better":
            u = float(np.clip((val - b["q05"]) / span, 0.0, 1.0))
        else:
            u = float(np.clip((b["q95"] - val) / span, 0.0, 1.0))
        total_q += b["weight"] * u * 100.0
        sub_scores.append((b["penalty_label"], u * 100.0))
    sub_scores.sort(key=lambda item: item[1])

    return {
        "joint_cluster": best_c,
        "joint_label": bundle["joint_names"][best_c],
        "centroid_dist": round(best_dist, 3),
        "Strict5_Q": round(total_q, 2),
        "top2_penalties": f"{sub_scores[0][0]}({sub_scores[0][1]:.0f}), {sub_scores[1][0]}({sub_scores[1][1]:.0f})",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, help="Single episode CSV path")
    ap.add_argument("--dir", type=Path, help="Folder of episode CSVs")
    ap.add_argument("--artifacts", type=Path, default=Path(__file__).resolve().parents[1] / "artifacts")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    bundle = joblib.load(args.artifacts / "strict5_clustering.joblib")
    qcfg = json.loads((args.artifacts / "strict5_quality_config.json").read_text(encoding="utf-8"))

    paths = []
    if args.csv:
        paths.append(args.csv)
    if args.dir:
        paths.extend(sorted(args.dir.glob("*.csv")))
    if not paths:
        raise SystemExit("Provide --csv or --dir")

    rows = []
    for p in paths:
        feats = extract_strict5_from_csv(p)
        res = score_and_assign(feats, bundle, qcfg)
        rows.append({"file": p.name, **res, **feats})
    out_df = pd.DataFrame(rows)
    print(out_df[["file", "joint_cluster", "joint_label", "Strict5_Q", "top2_penalties"]].to_string(index=False))
    if args.out:
        out_df.to_csv(args.out, index=False)
        print(f"Saved: {args.out}")


if __name__ == "__main__":
    main()
