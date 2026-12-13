#!/usr/bin/env python3
"""Build phase + novel-physics feature bank for the 2nd (sim, right-hand) dataset.

Outputs under ``ml/outputs/sim_right/``:
  - episode_phase_features.csv
  - frame_phase_kinematics.csv
  - episode_phase_counts.csv
  - novel_physics_features.csv
  - combined_feature_bank.csv
  - dataset_profile.json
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

from alice_arm_fk import (  # noqa: E402
    arm_chain,
    forward_kinematics_palm_pose,
    hand_closure,
)
from build_novel_physics_features import (  # noqa: E402
    angular_velocity,
    closure_thresholds,
    count_grasp_attempts,
    phase_mask,
    rot_to_tilt,
    safe_stats,
)
from build_phase_features import (  # noqa: E402
    ACTIVE_PHASES_RIGHT,
    aggregate_episode_features,
    derivatives,
    episode_kinematics,
    frame_table,
)
from dataset_io import (  # noqa: E402
    DEFAULT_SIDE,
    estimate_fps,
    hand_cols,
    joint_cols,
    list_episodes,
    load_episode,
)
from phases import estimate_phases_for_side  # noqa: E402

OUT = ROOT / "ml" / "outputs" / "sim_right"
VIZ_OUT = ROOT / "viz" / "outputs_2nd"
DATASET = "2nd"
SIDE = DEFAULT_SIDE[DATASET]


def extract_novel_right(episode: int, label: int, path: Path) -> dict[str, float]:
    df = load_episode(path, source="state", stride=1)
    chain = arm_chain(SIDE)
    jcols = joint_cols("state", "r")
    hcols = hand_cols("state", "r")
    t = df["timestamp"].to_numpy(float)
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        t = np.arange(len(df), dtype=float) / 9.31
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
    speed = np.linalg.norm(v_p, axis=1)
    az = a_p[:, 2]
    vz = v_p[:, 2]
    w = angular_velocity(R, t)
    wmag = np.linalg.norm(w, axis=1)
    phases = estimate_phases_for_side(palms, closure, t, side=SIDE)

    thr_lo, thr_hi = closure_thresholds(closure)
    release_i = len(df) - 1
    closed_seen = False
    for i in range(len(closure)):
        if closure[i] >= thr_hi:
            closed_seen = True
        if closed_seen and closure[i] <= thr_lo:
            release_i = i
            break

    m_carry = phase_mask(phases, "carry_left")
    m_place = phase_mask(phases, "place")
    m_lift = phase_mask(phases, "lift")
    m_grasp = phase_mask(phases, "grasp")
    m_approach = phase_mask(phases, "approach") | phase_mask(phases, "descend")
    m_transport = m_grasp | m_lift | m_carry | m_place

    row: dict[str, float] = {"episode": float(episode), "label": float(label)}

    for name, arr in [
        ("novel_palm_tip", tip),
        ("novel_palm_pitch", pitch),
        ("novel_palm_roll", roll),
        ("novel_omega", wmag),
    ]:
        row.update(safe_stats(f"{name}_carry", arr[m_carry] if m_carry.any() else arr[:0]))
        row.update(safe_stats(f"{name}_place", arr[m_place] if m_place.any() else arr[:0]))
    row["novel_palm_tip_at_release"] = float(tip[release_i])
    row["novel_palm_pitch_at_release"] = float(pitch[release_i])
    row["novel_palm_roll_at_release"] = float(roll[release_i])
    row["novel_omega_at_release"] = float(wmag[release_i])
    m_cp = m_carry | m_place
    row.update(safe_stats("novel_palm_tip_carryplace", tip[m_cp] if m_cp.any() else tip[:0]))
    row.update(safe_stats("novel_omega_carryplace", wmag[m_cp] if m_cp.any() else wmag[:0]))

    row.update(count_grasp_attempts(closure, t, approach_mask=m_approach))
    if m_approach.any():
        row["novel_approach_closure_max"] = float(np.max(closure[m_approach]))
        row["novel_approach_closure_std"] = float(np.std(closure[m_approach]))
        thr_mid = 0.5 * (thr_lo + thr_hi)
        row["novel_approach_frac_midclose"] = float(np.mean(closure[m_approach] >= thr_mid))
    else:
        row["novel_approach_closure_max"] = np.nan
        row["novel_approach_closure_std"] = np.nan
        row["novel_approach_frac_midclose"] = np.nan

    fingers = np.abs(hand[:, :4])
    thumb = np.abs(hand[:, 4:6])
    finger_std = np.std(fingers, axis=1)
    finger_mean = np.mean(fingers, axis=1)
    thumb_mean = np.mean(thumb, axis=1)
    thumb_gap = thumb_mean - finger_mean
    for prefix, arr, mask in [
        ("novel_finger_sync", finger_std, m_transport),
        ("novel_thumb_gap", thumb_gap, m_grasp | m_lift),
        ("novel_finger_mean", finger_mean, m_grasp | m_lift),
    ]:
        row.update(safe_stats(prefix, arr[mask] if mask.any() else arr[:0]))
    if (m_grasp | m_lift).any():
        mm = m_grasp | m_lift
        row["novel_finger_sync_at_grasplift_mean"] = float(np.mean(finger_std[mm]))
        row["novel_thumb_gap_at_grasplift_mean"] = float(np.mean(thumb_gap[mm]))
    else:
        row["novel_finger_sync_at_grasplift_mean"] = np.nan
        row["novel_thumb_gap_at_grasplift_mean"] = np.nan

    if m_lift.any() and np.sum(m_lift) >= 3:
        cl_lift = closure[m_lift]
        vz_lift = vz[m_lift]
        row["novel_lift_closure_drop"] = float(cl_lift[0] - cl_lift[-1])
        row["novel_lift_closure_slope"] = float(np.polyfit(np.arange(len(cl_lift)), cl_lift, 1)[0])
        if np.std(vz_lift) > 1e-9 and np.std(cl_lift) > 1e-9:
            row["novel_lift_vz_closure_corr"] = float(np.corrcoef(vz_lift, cl_lift)[0, 1])
        else:
            row["novel_lift_vz_closure_corr"] = np.nan
        row["novel_lift_closure_min"] = float(np.min(cl_lift))
    else:
        row["novel_lift_closure_drop"] = np.nan
        row["novel_lift_closure_slope"] = np.nan
        row["novel_lift_vz_closure_corr"] = np.nan
        row["novel_lift_closure_min"] = np.nan

    if m_place.any():
        az_p = az[m_place]
        vz_p = vz[m_place]
        z_p = palms[m_place, 2]
        row["novel_place_az_min"] = float(np.min(az_p))
        row["novel_place_az_maxabs"] = float(np.max(np.abs(az_p)))
        row["novel_place_vz_min"] = float(np.min(vz_p))
        i_low = int(np.argmin(z_p))
        lo = max(0, i_low - 2)
        hi = min(len(az_p), i_low + 3)
        row["novel_place_impact_az"] = float(np.max(np.abs(az_p[lo:hi])))
        row["novel_place_z_range"] = float(np.max(z_p) - np.min(z_p))
    else:
        row["novel_place_az_min"] = np.nan
        row["novel_place_az_maxabs"] = np.nan
        row["novel_place_vz_min"] = np.nan
        row["novel_place_impact_az"] = np.nan
        row["novel_place_z_range"] = np.nan

    # ~0.4s post-release window (time-based; 2nd data ≈9.3 fps).
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 1.0 / 9.31
    n_post = max(3, int(round(0.4 / max(dt, 1e-6))))
    post = slice(release_i, min(len(df), release_i + n_post))
    row["novel_post_release_speed_mean"] = float(np.mean(speed[post]))
    row["novel_post_release_speed_max"] = float(np.max(speed[post]))
    row["novel_post_release_omega_mean"] = float(np.mean(wmag[post]))
    row["novel_post_release_omega_max"] = float(np.max(wmag[post]))
    row["novel_post_release_vy_mean"] = float(np.mean(v_p[post, 1]))
    row["novel_post_release_vz_mean"] = float(np.mean(v_p[post, 2]))
    row["novel_release_index_frac"] = float(release_i / max(len(df) - 1, 1))

    # Sim-only fall window: 0.5 s after the hand opens, including the drop.
    # This is the 2nd failure definition (tilt/spin after release), not a retreat.
    n_fall = max(4, int(round(0.50 / max(dt, 1e-6))))
    fall_end = min(len(df) - 1, release_i + n_fall - 1)
    fall = slice(release_i, fall_end + 1)
    row["novel_fall_omega_max"] = float(np.max(wmag[fall]))
    row["novel_fall_speed_max"] = float(np.max(speed[fall]))
    row["novel_fall_vz_min"] = float(np.min(vz[fall]))
    row["novel_fall_tip_delta"] = float(tip[fall_end] - tip[release_i])
    row["novel_fall_pitch_delta"] = float(pitch[fall_end] - pitch[release_i])
    row["novel_fall_roll_delta"] = float(roll[fall_end] - roll[release_i])

    # 0.5 s strictly before the hand opens. Same signals, earlier window.
    n_pre = max(4, int(round(0.50 / max(dt, 1e-6))))
    pre_start = max(0, release_i - n_pre)
    pre = slice(pre_start, release_i)
    if pre.stop <= pre.start:
        pre = slice(pre_start, release_i + 1)
        pre_start = int(pre.start)
    row["novel_pre_omega_max"] = float(np.max(wmag[pre]))
    row["novel_pre_speed_max"] = float(np.max(speed[pre]))
    row["novel_pre_vz_min"] = float(np.min(vz[pre]))
    row["novel_pre_tip_delta"] = float(tip[release_i] - tip[pre_start])
    row["novel_pre_pitch_delta"] = float(pitch[release_i] - pitch[pre_start])
    row["novel_pre_roll_delta"] = float(roll[release_i] - roll[pre_start])

    # Event shapes used on the 1st dataset (instant / slope / delta), retargeted
    # to the right-hand sim sequence. These are not mean/rms/max clones.
    m_descend = phase_mask(phases, "descend")
    if m_descend.any():
        didx = np.flatnonzero(m_descend)
        contact = int(didx[int(np.argmin(palms[didx, 2]))])
        row["novel_descend_speed_at_contact"] = float(speed[contact])
    else:
        row["novel_descend_speed_at_contact"] = np.nan

    open_i = None
    open_j = None
    seen_closed = False
    for i in range(len(closure)):
        if closure[i] >= thr_hi:
            seen_closed = True
        elif seen_closed and open_i is None and closure[i] < thr_hi:
            open_i = i
        if open_i is not None and closure[i] <= thr_lo:
            open_j = i
            break
    if open_i is not None and open_j is not None and open_j > open_i:
        row["novel_open_duration_s"] = float(t[open_j] - t[open_i])
        cl_open = closure[open_i : open_j + 1]
        row["novel_open_closure_slope"] = float(np.polyfit(np.arange(len(cl_open)), cl_open, 1)[0])
    else:
        row["novel_open_duration_s"] = np.nan
        row["novel_open_closure_slope"] = np.nan

    if m_carry.any() and int(m_carry.sum()) >= 2:
        cl_c = closure[m_carry]
        row["novel_carry_closure_drop"] = float(cl_c[0] - cl_c[-1])
    else:
        row["novel_carry_closure_drop"] = np.nan
    return row


def refresh_novel_only() -> None:
    """Recompute novel/event columns and merge them into the existing bank."""
    eps = list_episodes(DATASET)
    rows = [extract_novel_right(ep, label, path) for ep, label, path in eps]
    novel_df = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
    novel_df.to_csv(OUT / "novel_physics_features.csv", index=False)
    novel_cols = [c for c in novel_df.columns if c.startswith("novel_")]
    bank_path = OUT / "combined_feature_bank.csv"
    if not bank_path.exists():
        raise FileNotFoundError(bank_path)
    bank = pd.read_csv(bank_path)
    keep = [c for c in bank.columns if not c.startswith("novel_")]
    bank = bank[keep].merge(novel_df[["episode", "label"] + novel_cols], on=["episode", "label"], how="inner")
    bank.to_csv(bank_path, index=False)
    print(f"refreshed novel features → {bank_path} ({len(novel_cols)} novel cols)")


def main() -> None:
    if "--novel-only" in sys.argv:
        refresh_novel_only()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    VIZ_OUT.mkdir(parents=True, exist_ok=True)

    eps = list_episodes(DATASET)
    print(f"Building sim-right feature bank: N={len(eps)} side={SIDE}")

    ep_rows = []
    frame_rows = []
    phase_counts = []
    novel_rows = []
    fps_vals = []

    for i, (ep, label, path) in enumerate(eps, 1):
        df = load_episode(path, source="state", stride=1)
        fps_vals.append(estimate_fps(df, DATASET))
        kin = episode_kinematics(df, source="state", side=SIDE)
        ep_rows.append(
            aggregate_episode_features(kin, label, ep, active_phases=ACTIVE_PHASES_RIGHT)
        )
        frame_rows.append(frame_table(kin, label, ep))
        vc = pd.Series(kin["phases"]).value_counts()
        phase_counts.append(
            {"episode": ep, "label": label, **{p: int(vc.get(p, 0)) for p in ACTIVE_PHASES_RIGHT}}
        )
        novel_rows.append(extract_novel_right(ep, label, path))
        if i % 8 == 0 or i == len(eps):
            print(f"  {i}/{len(eps)} episode {ep} phases={dict(vc)}")

    feat_df = pd.DataFrame(ep_rows).sort_values("episode").reset_index(drop=True)
    frame_df = pd.concat(frame_rows, ignore_index=True)
    phase_df = pd.DataFrame(phase_counts).sort_values("episode").reset_index(drop=True)
    novel_df = pd.DataFrame(novel_rows).sort_values("episode").reset_index(drop=True)

    feat_df.to_csv(OUT / "episode_phase_features.csv", index=False)
    feat_df.to_csv(VIZ_OUT / "episode_phase_features.csv", index=False)
    frame_df.to_csv(OUT / "frame_phase_kinematics.csv", index=False)
    frame_df.to_csv(VIZ_OUT / "frame_phase_kinematics.csv", index=False)
    phase_df.to_csv(OUT / "episode_phase_counts.csv", index=False)
    phase_df.to_csv(VIZ_OUT / "episode_phase_counts.csv", index=False)
    novel_df.to_csv(OUT / "novel_physics_features.csv", index=False)

    novel_cols = [c for c in novel_df.columns if c.startswith("novel_")]
    combined = feat_df.merge(novel_df[["episode", "label"] + novel_cols], on=["episode", "label"], how="inner")
    combined.to_csv(OUT / "combined_feature_bank.csv", index=False)

    n_success = int((feat_df["label"] == 1).sum())
    n_fail = int((feat_df["label"] == 0).sum())
    profile = {
        "dataset": DATASET,
        "side": SIDE,
        "n_episodes": int(len(feat_df)),
        "n_success": n_success,
        "n_fail": n_fail,
        "fps_median": float(np.median(fps_vals)),
        "fps_mean": float(np.mean(fps_vals)),
        "n_phase_features": int(feat_df.shape[1] - 2),
        "n_novel_features": int(len(novel_cols)),
        "n_combined_features": int(combined.shape[1] - 2),
        "phases": ACTIVE_PHASES_RIGHT,
        "motion_sequence": [
            "approach (right / -Y)",
            "descend (-Z)",
            "grasp",
            "lift (+Z)",
            "carry_left (+Y)",
            "place / release only",
        ],
        "schema": "observation.state.* / action.* → normalized to state.*/action.*",
        "notes": [
            "Simulation trajectories (not real robot logs).",
            "Right hand is the active manipulator.",
            "Place is open-hand drop only; no meaningful retreat phase (post-release → other).",
            "Column names and hand joint naming differ from 1st dataset; normalized in dataset_io.",
            "Do not reuse Strict5 / locked features from 1st data without re-selection.",
        ],
    }
    (OUT / "dataset_profile.json").write_text(json.dumps(profile, indent=2), encoding="utf-8")
    print(f"wrote {OUT}")
    print(
        f"N={profile['n_episodes']} ({n_success}/{n_fail}) "
        f"fps≈{profile['fps_median']:.2f} "
        f"phase={profile['n_phase_features']} novel={profile['n_novel_features']}"
    )


if __name__ == "__main__":
    main()
