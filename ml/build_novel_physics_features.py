#!/usr/bin/env python3
"""Build novel tip-over physics features NOT in the existing ~299 feature bank.

Families (CSV/FK only; no vision/force):
  1) palm tilt / angular velocity trajectories
  2) true regrasp / grasp-attempt counters
  3) finger sync / grip shape
  4) lift slip proxies
  5) place impact proxies
  6) residual momentum just after release
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "viz"))

from alice_arm_fk import (  # noqa: E402
    arm_chain,
    forward_kinematics_palm_pose,
    hand_closure,
)
from build_phase_features import derivatives  # noqa: E402
from phases import estimate_phases  # noqa: E402
from visualize_arm_motion import (  # noqa: E402
    DATA_ROOT,
    find_episode_csv,
    hand_cols,
    joint_cols,
    load_episode,
)

OUT = ROOT / "ml" / "outputs" / "novel_physics_features"
OUT.mkdir(parents=True, exist_ok=True)


def rot_to_tilt(R: np.ndarray) -> tuple[float, float, float]:
    """Palm z-axis vs world-up → tip/pitch/roll-like lean (rad)."""
    z_axis = R[:, 2]
    c = float(np.clip(z_axis[2], -1.0, 1.0))
    tip = float(np.arccos(c))  # 0 = palm z aligned with +Z
    pitch = float(np.arctan2(-z_axis[0], z_axis[2]))
    roll = float(np.arctan2(z_axis[1], z_axis[2]))
    return tip, pitch, roll


def angular_velocity(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Approximate body angular velocity from rotation matrices. Returns (T,3)."""
    T = len(t)
    w = np.zeros((T, 3), dtype=float)
    for i in range(1, T):
        dt = float(t[i] - t[i - 1])
        if dt <= 1e-9:
            continue
        dR = R[i] @ R[i - 1].T
        # vee(log(dR))/dt ; small-angle from skew-symmetric
        skew = 0.5 * (dR - dR.T)
        w[i] = np.array([skew[2, 1], skew[0, 2], skew[1, 0]]) / dt
    if T > 1:
        w[0] = w[1]
    return w


def closure_thresholds(cl: np.ndarray) -> tuple[float, float]:
    lo = float(np.min(cl))
    hi = float(np.max(cl))
    span = hi - lo
    if span < 1e-6:
        return lo, hi
    return lo + 0.25 * span, lo + 0.55 * span


def _local_peaks(x: np.ndarray, min_prominence: float) -> list[int]:
    """Simple 1D peak finder (no scipy dependency)."""
    peaks: list[int] = []
    if len(x) < 3:
        return peaks
    for i in range(1, len(x) - 1):
        if x[i] >= x[i - 1] and x[i] > x[i + 1]:
            left = float(np.min(x[max(0, i - 15) : i + 1]))
            right = float(np.min(x[i : min(len(x), i + 16)]))
            prom = float(x[i]) - max(left, right)
            if prom >= min_prominence:
                peaks.append(i)
    return peaks


def count_grasp_attempts(
    cl: np.ndarray,
    t: np.ndarray,
    approach_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Count close/reopen + approach partial-grasp proxies.

    Global hi/lo hysteresis alone often collapses to a single close on this
    dataset. Failed first grasps usually show as approach-phase closure
    oscillations well below the final secure closure.
    """
    thr_lo, thr_hi = closure_thresholds(cl)
    thr_mid = 0.5 * (thr_lo + thr_hi)
    secure_level = float(np.quantile(cl, 0.9))
    span = float(np.max(cl) - np.min(cl)) if len(cl) else 0.0

    state = 0
    n_close = 0
    first_close_t = np.nan
    secure_t = np.nan
    events_open_after_close = 0
    for i in range(len(cl)):
        if state == 0 and cl[i] >= thr_hi:
            state = 1
            n_close += 1
            if n_close == 1:
                first_close_t = float(t[i])
            secure_t = float(t[i])
        elif state == 1 and cl[i] <= thr_lo:
            state = 0
            if n_close >= 1:
                events_open_after_close += 1
    n_attempts = float(n_close if state == 1 else max(n_close, 1 if np.max(cl) > thr_lo else 0))
    n_reopen = float(events_open_after_close if state == 1 else max(0, events_open_after_close - 1))

    # Episode-level peaks relative to secure closure (not absolute mid thresh)
    prom = max(0.05 * span, 0.04)
    peaks = _local_peaks(cl, min_prominence=prom)
    strong_peaks = [i for i in peaks if cl[i] >= 0.45 * max(secure_level, 1e-6)]
    n_peak_attempts = float(len(strong_peaks))
    n_peak_regrasp = 0.0
    if len(strong_peaks) >= 2:
        for a, b in zip(strong_peaks[:-1], strong_peaks[1:]):
            dip = float(np.min(cl[a : b + 1]))
            if dip <= 0.35 * secure_level:
                n_peak_regrasp += 1.0

    approach_peaks = 0.0
    approach_partial_max = float(np.nan)
    approach_upcross = 0.0
    approach_mean = float(np.nan)
    approach_to_secure = float(np.nan)
    if approach_mask is not None and approach_mask.any():
        cl_a = cl[approach_mask]
        approach_partial_max = float(np.max(cl_a))
        approach_mean = float(np.mean(cl_a))
        approach_to_secure = float(approach_partial_max / max(secure_level, 1e-6))
        # Sensitive approach peaks: failed grasps sit ~0.2–0.5× secure
        ap_prom = max(0.04 * span, 0.03)
        apeaks = _local_peaks(cl_a, min_prominence=ap_prom)
        floor = max(0.12 * secure_level, 0.08)
        approach_peaks = float(sum(1 for i in apeaks if cl_a[i] >= floor))
        # upcrossings of 25% secure during approach
        thr_a = 0.25 * secure_level
        above = cl_a >= thr_a
        approach_upcross = float(np.sum((~above[:-1]) & above[1:]))

    time_first_to_secure = (
        float(secure_t - first_close_t)
        if np.isfinite(first_close_t) and np.isfinite(secure_t)
        else np.nan
    )
    has_regrasp = float(
        1.0
        if (
            n_reopen >= 1
            or n_close >= 2
            or n_peak_regrasp >= 1
            or n_peak_attempts >= 2
            or approach_peaks >= 2
            or approach_upcross >= 2
            or (np.isfinite(approach_to_secure) and approach_to_secure >= 0.25 and approach_peaks >= 1)
        )
        else 0.0
    )
    return {
        "novel_n_grasp_close_events": float(n_close),
        "novel_n_reopen_events": float(n_reopen),
        "novel_n_grasp_attempts": n_attempts,
        "novel_n_closure_peak_attempts": n_peak_attempts,
        "novel_n_peak_regrasp": n_peak_regrasp,
        "novel_n_approach_closure_peaks": approach_peaks,
        "novel_n_approach_closure_upcross": approach_upcross,
        "novel_approach_closure_mean": approach_mean,
        "novel_approach_to_secure_ratio": approach_to_secure,
        "novel_time_first_close_to_secure": time_first_to_secure,
        "novel_presecure_partial_close_max": float(np.max(cl)),
        "novel_approach_partial_close_max": approach_partial_max,
        "novel_has_regrasp": has_regrasp,
    }


def phase_mask(phases: list[str], name: str) -> np.ndarray:
    return np.asarray([p == name for p in phases], dtype=bool)


def safe_stats(prefix: str, x: np.ndarray) -> dict[str, float]:
    x = np.asarray(x, dtype=float).ravel()
    x = x[np.isfinite(x)]
    if x.size == 0:
        return {f"{prefix}_mean": np.nan, f"{prefix}_std": np.nan, f"{prefix}_rms": np.nan, f"{prefix}_maxabs": np.nan}
    return {
        f"{prefix}_mean": float(np.mean(x)),
        f"{prefix}_std": float(np.std(x)),
        f"{prefix}_rms": float(np.sqrt(np.mean(x**2))),
        f"{prefix}_maxabs": float(np.max(np.abs(x))),
    }


def extract_episode(episode: int, label: int) -> dict[str, float]:
    path = find_episode_csv(episode)
    df = load_episode(path, source="state", stride=1)
    chain = arm_chain("left")
    jcols = joint_cols("state", "l")
    hcols = hand_cols("state", "l")
    t = df["timestamp"].to_numpy(float)
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        t = np.arange(len(df), dtype=float) / 30.0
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
    phases = estimate_phases(palms, closure, t)
    ph = np.asarray(phases)

    # release index ~ first falling edge into open after being closed
    thr_lo, thr_hi = closure_thresholds(closure)
    release_i = len(df) - 1
    closed_seen = False
    for i in range(len(closure)):
        if closure[i] >= thr_hi:
            closed_seen = True
        if closed_seen and closure[i] <= thr_lo:
            release_i = i
            break

    m_carry = phase_mask(phases, "carry_right")
    m_place = phase_mask(phases, "place")
    m_lift = phase_mask(phases, "lift")
    m_grasp = phase_mask(phases, "grasp")
    m_approach = phase_mask(phases, "approach")
    m_transport = m_grasp | m_lift | m_carry | m_place

    row: dict[str, float] = {"episode": float(episode), "label": float(label)}

    # --- 1) tilt / angular velocity ---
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
    # carry+place combined instability
    m_cp = m_carry | m_place
    row.update(safe_stats("novel_palm_tip_carryplace", tip[m_cp] if m_cp.any() else tip[:0]))
    row.update(safe_stats("novel_omega_carryplace", wmag[m_cp] if m_cp.any() else wmag[:0]))

    # --- 2) regrasp / attempts ---
    row.update(count_grasp_attempts(closure, t, approach_mask=m_approach))
    if m_approach.any():
        row["novel_approach_closure_max"] = float(np.max(closure[m_approach]))
        row["novel_approach_closure_std"] = float(np.std(closure[m_approach]))
        # fraction of approach spent above mid-close (failed grasp linger)
        thr_lo, thr_hi = closure_thresholds(closure)
        thr_mid = 0.5 * (thr_lo + thr_hi)
        row["novel_approach_frac_midclose"] = float(np.mean(closure[m_approach] >= thr_mid))
    else:
        row["novel_approach_closure_max"] = np.nan
        row["novel_approach_closure_std"] = np.nan
        row["novel_approach_frac_midclose"] = np.nan

    # --- 3) finger sync / grip shape ---
    # hand: index, middle, pinky, ring, thumb_y, thumb_p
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

    # --- 4) lift slip proxies ---
    if m_lift.any() and np.sum(m_lift) >= 3:
        cl_lift = closure[m_lift]
        vz_lift = vz[m_lift]
        row["novel_lift_closure_drop"] = float(cl_lift[0] - cl_lift[-1])
        row["novel_lift_closure_slope"] = float(
            np.polyfit(np.arange(len(cl_lift)), cl_lift, 1)[0]
        )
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

    # --- 5) place impact ---
    if m_place.any():
        az_p = az[m_place]
        vz_p = vz[m_place]
        z_p = palms[m_place, 2]
        row["novel_place_az_min"] = float(np.min(az_p))  # strong downward decel is negative? az of palm
        row["novel_place_az_maxabs"] = float(np.max(np.abs(az_p)))
        row["novel_place_vz_min"] = float(np.min(vz_p))
        # impact proxy: peak |az| near lowest z
        i_low = int(np.argmin(z_p))
        lo = max(0, i_low - 3)
        hi = min(len(az_p), i_low + 4)
        row["novel_place_impact_az"] = float(np.max(np.abs(az_p[lo:hi])))
        row["novel_place_z_range"] = float(np.max(z_p) - np.min(z_p))
    else:
        row["novel_place_az_min"] = np.nan
        row["novel_place_az_maxabs"] = np.nan
        row["novel_place_vz_min"] = np.nan
        row["novel_place_impact_az"] = np.nan
        row["novel_place_z_range"] = np.nan

    # --- 6) residual momentum after release ---
    post = slice(release_i, min(len(df), release_i + 12))  # ~0.4s
    row["novel_post_release_speed_mean"] = float(np.mean(speed[post]))
    row["novel_post_release_speed_max"] = float(np.max(speed[post]))
    row["novel_post_release_omega_mean"] = float(np.mean(wmag[post]))
    row["novel_post_release_omega_max"] = float(np.max(wmag[post]))
    row["novel_post_release_vy_mean"] = float(np.mean(v_p[post, 1]))
    row["novel_post_release_vz_mean"] = float(np.mean(v_p[post, 2]))

    row["novel_release_index_frac"] = float(release_i / max(len(df) - 1, 1))
    return row


def list_episodes() -> list[tuple[int, int]]:
    rows = []
    for split, label in (("success", 1), ("fail", 0)):
        for path in sorted((DATA_ROOT / split).glob("episode_*.csv")):
            ep = int(path.stem.split("_")[1])
            rows.append((ep, label))
    return sorted(rows)


def main() -> None:
    eps = list_episodes()
    print(f"Extracting novel physics features for {len(eps)} episodes...")
    rows = []
    for i, (ep, lab) in enumerate(eps, 1):
        row = extract_episode(ep, lab)
        rows.append(row)
        if i % 8 == 0 or i == len(eps):
            print(f"  {i}/{len(eps)} episode {ep}")
    df = pd.DataFrame(rows).sort_values("episode").reset_index(drop=True)
    feat_cols = [c for c in df.columns if c.startswith("novel_")]
    df.to_csv(OUT / "novel_physics_features.csv", index=False)
    meta = {
        "n_episodes": int(len(df)),
        "n_features": int(len(feat_cols)),
        "features": feat_cols,
        "families": {
            "tilt_omega": [
                c
                for c in feat_cols
                if any(k in c for k in ("palm_tip", "palm_pitch", "palm_roll", "omega"))
                and "post_release" not in c
            ],
            "regrasp": [
                c
                for c in feat_cols
                if any(
                    k in c
                    for k in (
                        "n_grasp",
                        "n_reopen",
                        "n_closure",
                        "n_peak",
                        "n_approach_closure",
                        "regrasp",
                        "partial_close",
                        "approach_closure",
                        "approach_frac_midclose",
                        "approach_to_secure",
                        "approach_closure_mean",
                        "first_close",
                    )
                )
            ],
            "finger": [c for c in feat_cols if "finger" in c or "thumb" in c],
            "lift_slip": [c for c in feat_cols if c.startswith("novel_lift_")],
            "place_impact": [
                c
                for c in feat_cols
                if c.startswith("novel_place_")
                or (
                    any(k in c for k in ("palm_tip_place", "palm_pitch_place", "palm_roll_place", "omega_place"))
                    and "carryplace" not in c
                )
            ],
            "post_release": [c for c in feat_cols if "post_release" in c or "release_index" in c],
        },
    }
    (OUT / "novel_feature_list.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"wrote {OUT / 'novel_physics_features.csv'} ({len(feat_cols)} features)")


if __name__ == "__main__":
    main()
