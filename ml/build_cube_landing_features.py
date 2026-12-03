#!/usr/bin/env python3
"""Cube bottom-face landing proxies for the 2nd sim dataset.

The CSV has **no object pose**. Under a rigid-grasp assumption the cube's
uprightness at release tracks palm orientation, and tumble risk tracks
carry-time tip/ω instability + release impact (vz/speed/ω).

Post-release hand motion is kept only as a short ``release_tail`` window
(residual momentum imparted to the cube) — not a full retreat phase.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "viz"))
sys.path.insert(0, str(ROOT / "ml"))

from alice_arm_fk import arm_chain, forward_kinematics_palm_pose, hand_closure  # noqa: E402
from build_novel_physics_features import (  # noqa: E402
    angular_velocity,
    closure_thresholds,
    rot_to_tilt,
)
from build_phase_features import derivatives  # noqa: E402
from dataset_io import DEFAULT_SIDE, hand_cols, joint_cols, list_episodes, load_episode  # noqa: E402
from phases import estimate_phases_for_side  # noqa: E402

OUT = ROOT / "ml" / "outputs" / "sim_right"
DATASET = "2nd"
SIDE = DEFAULT_SIDE[DATASET]
TAIL_SEC = 0.50  # residual momentum window after release


def extract_cube_landing(episode: int, label: int, path: Path) -> dict[str, float]:
    df = load_episode(path, source="state", stride=1)
    chain = arm_chain(SIDE)
    jcols = joint_cols("state", "r")
    hcols = hand_cols("state", "r")
    t = df["timestamp"].to_numpy(float)
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        t = np.arange(len(df), dtype=float) / 9.31
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / 9.31

    q = df[jcols].to_numpy(float)
    hand = df[hcols].to_numpy(float)
    closure = np.array([hand_closure(h) for h in hand], float)

    palms = np.zeros((len(df), 3), float)
    R = np.zeros((len(df), 3, 3), float)
    tip = np.zeros(len(df), float)
    pitch = np.zeros(len(df), float)
    roll = np.zeros(len(df), float)
    for i, qi in enumerate(q):
        p, Ri = forward_kinematics_palm_pose(chain, qi)
        palms[i] = p
        R[i] = Ri
        tip[i], pitch[i], roll[i] = rot_to_tilt(Ri)  # type: ignore[misc]

    v_p, a_p, _ = derivatives(palms, t)
    w = angular_velocity(R, t)
    wmag = np.linalg.norm(w, axis=1)
    speed = np.linalg.norm(v_p, axis=1)
    phases = np.asarray(estimate_phases_for_side(palms, closure, t, side=SIDE))

    thr_lo, thr_hi = closure_thresholds(closure)
    persist = max(2, len(closure) // 80)
    grasp_i = int(np.argmax(closure >= thr_hi)) if (closure.max() - closure.min()) > 1e-3 else len(closure) // 3
    for i in range(grasp_i, int(0.85 * len(closure)) - persist):
        if closure[i] < thr_hi and np.all(closure[i + 1 : i + 1 + persist] >= thr_hi):
            grasp_i = i + 1

    release_i = len(df) - 1
    closed = False
    for i in range(len(closure)):
        if closure[i] >= thr_hi:
            closed = True
        if closed and closure[i] <= thr_lo:
            release_i = i
            break

    grasp_i = int(np.clip(grasp_i, 0, max(0, release_i - 2)))
    held = slice(grasp_i, release_i + 1)
    z_peak_i = grasp_i + int(np.argmax(palms[held, 2]))
    carry = slice(z_peak_i, release_i + 1)
    m_carry = phases == "carry_left"
    if m_carry.any():
        carry_idx = np.where(m_carry)[0]
        # prefer phase carry, else zpeak→release
        if carry_idx[-1] > carry_idx[0]:
            carry = slice(int(carry_idx[0]), int(carry_idx[-1]) + 1)

    n_tail = max(3, int(round(TAIL_SEC / max(dt, 1e-6))))
    tail = slice(release_i, min(len(df), release_i + n_tail))

    palm_z = R[release_i, :, 2]
    # |palm_z · world_up|: 1 ⇒ palm normal vertical (cube upright if grip-aligned)
    upright = float(abs(palm_z[2]))
    # angle of palm normal from vertical (rad)
    upright_angle = float(np.arccos(np.clip(upright, 0.0, 1.0)))

    fingers = np.abs(hand[:, :4])
    row: dict[str, float] = {
        "episode": float(episode),
        "label": float(label),
        # --- orientation at release (direct upright proxy) ---
        "cube_upright_release": upright,
        "cube_upright_angle_release": upright_angle,
        "cube_tip_release": float(tip[release_i]),
        "cube_pitch_release": float(pitch[release_i]),
        "cube_roll_release": float(roll[release_i]),
        # --- tip-over risk while carrying ---
        "cube_tip_carry_mean": float(np.mean(tip[carry])) if carry.stop > carry.start else np.nan,
        "cube_tip_carry_std": float(np.std(tip[carry])) if carry.stop > carry.start else np.nan,
        "cube_tip_carry_max": float(np.max(tip[carry])) if carry.stop > carry.start else np.nan,
        "cube_tip_delta_carry": float(tip[release_i] - tip[z_peak_i]),
        "cube_omega_carry_mean": float(np.mean(wmag[carry])) if carry.stop > carry.start else np.nan,
        "cube_omega_carry_max": float(np.max(wmag[carry])) if carry.stop > carry.start else np.nan,
        "cube_omega_carry_rms": float(np.sqrt(np.mean(wmag[carry] ** 2))) if carry.stop > carry.start else np.nan,
        # --- release impact / imparted momentum ---
        "cube_omega_release": float(wmag[release_i]),
        "cube_speed_release": float(speed[release_i]),
        "cube_vxy_release": float(np.linalg.norm(v_p[release_i, :2])),
        "cube_vz_release": float(v_p[release_i, 2]),
        "cube_az_release": float(a_p[release_i, 2]),
        "cube_drop_height": float(palms[z_peak_i, 2] - palms[release_i, 2]),
        "cube_z_release": float(palms[release_i, 2]),
        # --- grip quality at release (asymmetric grip → tumble) ---
        "cube_finger_std_release": float(np.std(fingers[release_i])),
        "cube_finger_mean_release": float(np.mean(fingers[release_i])),
        "cube_closure_release": float(closure[release_i]),
        # --- short post-release tail (residual ω/speed into free flight) ---
        "cube_omega_tail_mean": float(np.mean(wmag[tail])),
        "cube_omega_tail_max": float(np.max(wmag[tail])),
        "cube_speed_tail_mean": float(np.mean(speed[tail])),
        "cube_speed_tail_max": float(np.max(speed[tail])),
        "cube_tip_tail_mean": float(np.mean(tip[tail])),
        "cube_release_index_frac": float(release_i / max(len(df) - 1, 1)),
    }
    return row


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    eps = list_episodes(DATASET)
    rows = [extract_cube_landing(ep, lab, path) for ep, lab, path in eps]
    df = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
    feat_cols = [c for c in df.columns if c.startswith("cube_")]
    df.to_csv(OUT / "cube_landing_features.csv", index=False)

    # merge into combined bank if present
    bank_path = OUT / "combined_feature_bank.csv"
    if bank_path.exists():
        bank = pd.read_csv(bank_path)
        # drop previous cube_ cols if re-running
        keep = [c for c in bank.columns if not c.startswith("cube_")]
        bank = bank[keep].merge(df[["episode", "label"] + feat_cols], on=["episode", "label"], how="inner")
        bank.to_csv(bank_path, index=False)
        print(f"merged into {bank_path} → {bank.shape[1] - 2} features")

    meta = {
        "n_episodes": int(len(df)),
        "n_features": int(len(feat_cols)),
        "features": feat_cols,
        "assumption": (
            "No cube pose in CSV. Proxies assume rigid grasp: cube uprightness ≈ palm "
            "normal vs world-up at release; tumble risk ≈ carry tip/ω + release speed/ω."
        ),
        "families": {
            "upright_at_release": [c for c in feat_cols if "upright" in c or c.endswith("_release") and any(k in c for k in ("tip", "pitch", "roll"))],
            "carry_stability": [c for c in feat_cols if "carry" in c],
            "release_impact": [c for c in feat_cols if any(k in c for k in ("speed_release", "vz_release", "vxy_release", "az_release", "drop_height", "omega_release", "z_release"))],
            "grip": [c for c in feat_cols if "finger" in c or "closure_release" in c],
            "release_tail": [c for c in feat_cols if "tail" in c],
        },
        "tail_seconds": TAIL_SEC,
    }
    (OUT / "cube_landing_feature_list.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {OUT / 'cube_landing_features.csv'} ({len(feat_cols)} features)")


if __name__ == "__main__":
    main()
