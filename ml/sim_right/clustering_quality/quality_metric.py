#!/usr/bin/env python3
"""Problem 4: Motion Quality Metric calculation (Q1_base and QC2_soft_blend)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

PHYS_SPEC = [
    ("palm_motion_onset_detected", "invert"),
    ("palm_motion_onset_relative_to_opening_complete_s", "as_is"),
    ("rep_hold_cancel", "as_is"),
    ("log_release_trans_energy", "invert"),
    ("grasp_max_hand_closure", "invert"),
    ("rep_hold_elbow_wrist", "as_is"),
]


def load_quality_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def compute_quality_scores(
    df: pd.DataFrame,
    quality_cfg: dict[str, Any],
    cluster_soft_score: np.ndarray | None = None,
) -> pd.DataFrame:
    """Compute pure physical Q1_base (0-100) and cluster-blended QC2_soft_blend (0-100)."""
    params = quality_cfg["normalization_params"]
    u: dict[str, np.ndarray] = {}
    for col, direction in PHYS_SPEC:
        arr = df[col].to_numpy(float)
        if col == "palm_motion_onset_detected":
            u[col] = 1.0 - np.clip(arr, 0.0, 1.0)
        else:
            p = params[col]
            span = max(float(p["q95"]) - float(p["q05"]), 1e-6)
            raw_u = np.clip((arr - float(p["q05"])) / span, 0.0, 1.0)
            u[col] = raw_u if direction == "as_is" else (1.0 - raw_u)

    u_onset = 0.5 * u["palm_motion_onset_detected"] + 0.5 * u["palm_motion_onset_relative_to_opening_complete_s"]
    u_k = u["rep_hold_cancel"]
    u_e = u["log_release_trans_energy"]
    u_gc = 0.55 * u["grasp_max_hand_closure"] + 0.45 * u["rep_hold_elbow_wrist"]

    q1 = 100.0 * (0.35 * u_onset + 0.30 * u_k + 0.20 * u_e + 0.15 * u_gc)

    out = pd.DataFrame({
        "Q1_base": np.round(q1, 2),
        "sub_onset_35": np.round(100.0 * u_onset, 1),
        "sub_cancel_K_30": np.round(100.0 * u_k, 1),
        "sub_energy_E_20": np.round(100.0 * u_e, 1),
        "sub_grip_coord_15": np.round(100.0 * u_gc, 1),
    })

    if cluster_soft_score is not None:
        qc2 = 0.70 * q1 + 0.30 * np.asarray(cluster_soft_score, dtype=float)
        out.insert(0, "QC2_soft_blend", np.round(qc2, 2))
    return out
