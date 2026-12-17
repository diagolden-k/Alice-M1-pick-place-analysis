#!/usr/bin/env python3
"""Problem 3: Cluster model utilities (J0/J1/J2 centroid assignment & soft membership)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CLUSTER_COLS = [
    "rep_hold_cancel",
    "rep_rel_tilt_deg",
    "palm_motion_onset_relative_to_opening_complete_s",
    "log_release_trans_energy",
    "rep_hold_elbow_wrist",
    "grasp_max_hand_closure",
]

CLUSTER_NAMES = {
    "J0": "정상·안정 제어형 (Clean / Stable Control)",
    "J1": "운반 불안정·과파지형 (Unstable Carry / Over-Grip)",
    "J2": "조기 손바닥 이동·고충격 실패형 (Early Palm Move / High Impact)",
}


def fit_and_export_cluster_model(assignments_csv: Path, out_json: Path) -> dict[str, Any]:
    """Fit J0/J1/J2 centroids in robust-scaled space and save to JSON."""
    df = pd.read_csv(assignments_csv)
    X_raw = df[CLUSTER_COLS].to_numpy(float)
    med = np.median(X_raw, axis=0)
    q75, q25 = np.percentile(X_raw, [75, 25], axis=0)
    iqr = q75 - q25
    scale = np.where(iqr > 1e-6, iqr / 1.349, np.maximum(np.std(X_raw, axis=0), 1e-6))

    X_scaled = np.clip((X_raw - med) / scale, -2.5, 2.5)
    centroids = {
        k: X_scaled[df["joint_cluster"] == k].mean(axis=0).tolist()
        for k in ("J0", "J1", "J2")
    }

    payload = {
        "feature_cols": CLUSTER_COLS,
        "clip": 2.5,
        "temperature": 4.0,
        "median": med.tolist(),
        "scale": scale.tolist(),
        "centroids": centroids,
        "cluster_names": CLUSTER_NAMES,
        "cluster_anchor_scores": {"J0": 100.0, "J1": 45.0, "J2": 10.0},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload


def predict_clusters(df: pd.DataFrame, model_cfg: dict[str, Any]) -> pd.DataFrame:
    """Assign J0/J1/J2 hard label and soft membership probabilities."""
    cols = model_cfg["feature_cols"]
    med = np.asarray(model_cfg["median"], dtype=float)
    scale = np.asarray(model_cfg["scale"], dtype=float)
    clip = float(model_cfg["clip"])
    temp = float(model_cfg["temperature"])

    X_raw = df[cols].to_numpy(float)
    X_scaled = np.clip((X_raw - med) / scale, -clip, clip)

    keys = ("J0", "J1", "J2")
    d2 = np.column_stack([
        np.sum((X_scaled - np.asarray(model_cfg["centroids"][k], dtype=float)) ** 2, axis=1)
        for k in keys
    ])
    hard_idx = np.argmin(d2, axis=1)
    logits = -d2 / temp
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits)
    probs /= probs.sum(axis=1, keepdims=True)

    anchors = model_cfg["cluster_anchor_scores"]
    s_cluster = probs[:, 0] * anchors["J0"] + probs[:, 1] * anchors["J1"] + probs[:, 2] * anchors["J2"]

    return pd.DataFrame({
        "cluster_id": [keys[i] for i in hard_idx],
        "cluster_label": [model_cfg["cluster_names"][keys[i]] for i in hard_idx],
        "prob_J0": np.round(probs[:, 0], 4),
        "prob_J1": np.round(probs[:, 1], 4),
        "prob_J2": np.round(probs[:, 2], 4),
        "cluster_soft_score": np.round(s_cluster, 2),
    })
