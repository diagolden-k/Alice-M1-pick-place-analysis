"""Pick-and-place phase segmentation for Alice M1 arm trajectories.

- ``estimate_phases`` / ``PHASE_NAMES``: 1st dataset, **left** arm
  approach → grasp → lift → carry_right → place → retreat
- ``estimate_phases_right`` / ``PHASE_NAMES_RIGHT``: 2nd sim dataset, **right** arm
  approach (→right/−Y) → descend → grasp → lift → carry_left (→left/+Y) → place → retreat
"""

from __future__ import annotations

import numpy as np

PHASE_NAMES = (
    "approach",
    "grasp",
    "lift",
    "carry_right",
    "place",
    "retreat",
    "other",
)

PHASE_NAMES_RIGHT = (
    "approach",
    "descend",
    "grasp",
    "lift",
    "carry_left",
    "place",
    "retreat",
    "other",
)

PHASE_COLORS = {
    "approach": "#4C78A8",
    "descend": "#9D755D",
    "grasp": "#F58518",
    "lift": "#54A24B",
    "carry_right": "#B279A2",
    "carry_left": "#B279A2",
    "place": "#E45756",
    "retreat": "#72B7B2",
    "other": "#9E9E9E",
}


def _smooth(x: np.ndarray, win: int = 7) -> np.ndarray:
    if len(x) < win:
        return np.asarray(x, dtype=float).copy()
    kern = np.ones(win) / win
    return np.convolve(np.asarray(x, dtype=float), kern, mode="same")


def _rising_edge(x: np.ndarray, thr: float, persist: int = 5) -> int:
    for i in range(0, len(x) - persist):
        if x[i] < thr and np.all(x[i + 1 : i + 1 + persist] >= thr):
            return i + 1
    # fallback: first above threshold
    idx = np.where(x >= thr)[0]
    return int(idx[0]) if len(idx) else len(x) // 3


def _falling_edge(x: np.ndarray, thr: float, start: int, persist: int = 5) -> int:
    for i in range(start, len(x) - persist):
        if x[i] >= thr and np.all(x[i + 1 : i + 1 + persist] < thr):
            return i + 1
    idx = np.where(x[start:] < thr)[0]
    return int(start + idx[0]) if len(idx) else len(x) - 1


def estimate_phases(palm: np.ndarray, closure: np.ndarray, timestamps: np.ndarray) -> list[str]:
    """Segment left-arm pick-and-place in torso frame.

    Axes: +X forward, +Y left, +Z up.
    Sequence: approach -> grasp -> lift -> carry_right -> place
    (descend while opening) -> retreat (open hand, clear left / +Y).
    """
    t = len(palm)
    if t < 12:
        return ["other"] * t

    py = _smooth(palm[:, 1])
    pz = _smooth(palm[:, 2])
    cl = _smooth(closure)

    ts = np.asarray(timestamps, dtype=float)
    if len(ts) != t or np.any(np.diff(ts) <= 0):
        ts = np.arange(t, dtype=float) / 30.0

    vy = np.gradient(py, ts)
    vz = np.gradient(pz, ts)

    cl_min, cl_max = float(np.min(cl)), float(np.max(cl))
    span = cl_max - cl_min
    if span < 1e-3:
        # Almost no grasp signal: split by kinematics only
        z_peak = int(np.argmax(pz))
        thirds = [t // 6, t // 3, z_peak, (z_peak + t) // 2, int(t * 0.85)]
        cuts = [int(np.clip(c, 1, t - 1)) for c in thirds]
        for i in range(1, len(cuts)):
            cuts[i] = max(cuts[i], cuts[i - 1] + 1)
        names = ["approach", "grasp", "lift", "carry_right", "place", "retreat"]
        phases = []
        bounds = [0, *cuts, t]
        for i in range(t):
            for k in range(len(names)):
                if bounds[k] <= i < bounds[k + 1]:
                    phases.append(names[k])
                    break
        return phases

    hi = cl_min + 0.55 * span
    lo = cl_min + 0.25 * span

    grasp_i = _rising_edge(cl, hi, persist=max(3, t // 80))
    release_i = _falling_edge(cl, lo, start=min(t - 2, grasp_i + max(8, t // 20)), persist=max(3, t // 80))
    if release_i <= grasp_i + 5:
        release_i = min(t - 1, int(grasp_i + 0.55 * (t - grasp_i)))

    # Lift / carry around height peak while grasped
    grasp_window = slice(grasp_i, max(grasp_i + 1, release_i))
    z_peak_i = grasp_i + int(np.argmax(pz[grasp_window]))
    z_peak_i = int(np.clip(z_peak_i, grasp_i + 1, release_i))

    lift_h = float(pz[z_peak_i] - pz[grasp_i])
    drop_thr = pz[z_peak_i] - max(0.02, 0.20 * abs(lift_h))

    # Place starts when descending after peak (or at release if earlier)
    descent_i = release_i
    for i in range(z_peak_i, release_i + 1):
        if pz[i] <= drop_thr and vz[i] < 0:
            descent_i = i
            break
    place_i = int(min(descent_i, release_i))
    place_i = int(np.clip(place_i, z_peak_i, release_i))

    # Short grasp hold right after closure onset
    grasp_end = int(np.clip(grasp_i + max(6, int(0.04 * t)), grasp_i + 1, z_peak_i))

    # Retreat: after release, open hand clears to the left (+Y)
    retreat_i = release_i
    for i in range(release_i, t - 1):
        if cl[i] <= hi and vy[i] > 0.01:
            retreat_i = i
            break
    else:
        retreat_i = min(t - 1, release_i + max(3, (t - release_i) // 3))

    # If place would be empty, keep a few frames before retreat
    if retreat_i <= place_i:
        retreat_i = min(t - 1, place_i + max(3, (t - place_i) // 4))
    if retreat_i <= release_i and release_i < t - 1:
        # place covers release..retreat, retreat the rest
        retreat_i = max(retreat_i, min(t - 1, release_i + max(2, (t - release_i) // 5)))

    # Enforce strict increasing cuts
    grasp_i = int(np.clip(grasp_i, 1, t - 6))
    grasp_end = int(np.clip(grasp_end, grasp_i + 1, t - 5))
    z_peak_i = int(np.clip(z_peak_i, grasp_end + 1, t - 4))
    place_i = int(np.clip(place_i, z_peak_i, t - 3))
    retreat_i = int(np.clip(retreat_i, place_i + 1, t - 1))

    # Guarantee carry has at least 1 frame when possible
    if place_i == z_peak_i and place_i < t - 3:
        place_i = min(place_i + 1, retreat_i - 1)

    phases: list[str] = []
    for i in range(t):
        if i < grasp_i:
            phases.append("approach")
        elif i < grasp_end:
            phases.append("grasp")
        elif i < z_peak_i:
            phases.append("lift")
        elif i < place_i:
            phases.append("carry_right")
        elif i < retreat_i:
            phases.append("place")
        else:
            phases.append("retreat")
    return phases


def estimate_phases_right(
    palm: np.ndarray,
    closure: np.ndarray,
    timestamps: np.ndarray,
) -> list[str]:
    """Segment right-arm sim pick-and-place in torso frame.

    Axes: +X forward, +Y left, +Z up.
    Sequence (2nd dataset): move right (−Y) → lower (−Z) → grasp → lift
    → move left (+Y) → place/release → residual retreat.
    """
    t = len(palm)
    if t < 12:
        return ["other"] * t

    # Slightly shorter smooth window for ~9 Hz sim streams.
    win = 5 if t < 220 else 7
    py = _smooth(palm[:, 1], win=win)
    pz = _smooth(palm[:, 2], win=win)
    cl = _smooth(closure, win=win)

    ts = np.asarray(timestamps, dtype=float)
    if len(ts) != t or np.any(np.diff(ts) <= 0):
        ts = np.arange(t, dtype=float) / 9.31

    px = _smooth(palm[:, 0], win=win)
    vx = np.gradient(px, ts)
    vy = np.gradient(py, ts)
    vz = np.gradient(pz, ts)
    speed = np.sqrt(vx**2 + vy**2 + vz**2)

    cl_min, cl_max = float(np.min(cl)), float(np.max(cl))
    span = cl_max - cl_min
    names = ["approach", "descend", "grasp", "lift", "carry_left", "place", "retreat"]
    if span < 1e-3:
        z_peak = int(np.argmax(pz))
        cuts_raw = [t // 8, t // 5, t // 3, z_peak, (z_peak + t) // 2, int(t * 0.85)]
        cuts = [int(np.clip(c, 1, t - 1)) for c in cuts_raw]
        for i in range(1, len(cuts)):
            cuts[i] = max(cuts[i], cuts[i - 1] + 1)
        phases: list[str] = []
        bounds = [0, *cuts, t]
        for i in range(t):
            for k in range(len(names)):
                if bounds[k] <= i < bounds[k + 1]:
                    phases.append(names[k])
                    break
        return phases

    hi = cl_min + 0.55 * span
    lo = cl_min + 0.25 * span
    persist = max(2, t // 80)

    # Prefer last secure closure onset (sim often has an early partial spike).
    grasp_i = _rising_edge(cl, hi, persist=persist)
    # If a stronger closure happens later before mid-episode, take the last rise to hi.
    for i in range(grasp_i + persist, int(t * 0.85) - persist):
        if cl[i] < hi and np.all(cl[i + 1 : i + 1 + persist] >= hi):
            grasp_i = i + 1

    release_i = _falling_edge(
        cl, lo, start=min(t - 2, grasp_i + max(6, t // 25)), persist=persist
    )
    if release_i <= grasp_i + 4:
        release_i = min(t - 1, int(grasp_i + 0.55 * (t - grasp_i)))

    grasp_window = slice(grasp_i, max(grasp_i + 1, release_i))
    z_peak_i = grasp_i + int(np.argmax(pz[grasp_window]))
    z_peak_i = int(np.clip(z_peak_i, grasp_i + 1, release_i))

    lift_h = float(pz[z_peak_i] - pz[grasp_i])
    drop_thr = pz[z_peak_i] - max(0.015, 0.20 * abs(lift_h))

    descent_i = release_i
    for i in range(z_peak_i, release_i + 1):
        if pz[i] <= drop_thr and vz[i] < 0:
            descent_i = i
            break
    place_i = int(np.clip(min(descent_i, release_i), z_peak_i, release_i))

    grasp_end = int(np.clip(grasp_i + max(3, int(0.03 * t)), grasp_i + 1, z_peak_i))

    # Pre-grasp: approach (−Y) then descend (−Z).
    spd_thr = max(0.01, 0.15 * float(np.nanpercentile(speed, 75)))
    motion_i = 0
    for i in range(0, max(1, grasp_i - 2)):
        if speed[i] >= spd_thr:
            motion_i = i
            break

    pre = slice(motion_i, max(motion_i + 1, grasp_i))
    if grasp_i - motion_i >= 4:
        # Rightmost palm during approach (−Y): end of "move right".
        y_min_rel = int(np.argmin(py[pre]))
        y_min_i = motion_i + y_min_rel
    else:
        y_min_i = max(motion_i, grasp_i - 1)

    # Descend starts after lateral approach finishes (at/near y_min), with a
    # z-drop fallback when the Y extremum collapses onto the grasp frame.
    z_start = float(pz[motion_i])
    z_grasp = float(pz[grasp_i])
    z_drop = z_start - z_grasp
    if y_min_i + 3 < grasp_i:
        descend_i = y_min_i
    elif z_drop > 0.02:
        late_z = z_start - 0.65 * z_drop
        descend_i = grasp_i
        for i in range(motion_i, grasp_i):
            if pz[i] <= late_z:
                descend_i = i
                break
    else:
        descend_i = int(motion_i + 0.70 * (grasp_i - motion_i))

    descend_i = int(np.clip(descend_i, motion_i + 1 if motion_i + 1 < grasp_i else motion_i, grasp_i))
    if descend_i <= motion_i and grasp_i > motion_i + 1:
        descend_i = motion_i + max(1, int(0.70 * (grasp_i - motion_i)))

    # Retreat: after release, residual motion (often +Y then settle).
    retreat_i = release_i
    for i in range(release_i, t - 1):
        if cl[i] <= hi and (abs(vy[i]) > 0.01 or abs(vz[i]) > 0.01):
            retreat_i = i
            break
    else:
        retreat_i = min(t - 1, release_i + max(2, (t - release_i) // 3))

    if retreat_i <= place_i:
        retreat_i = min(t - 1, place_i + max(2, (t - place_i) // 4))
    if retreat_i <= release_i and release_i < t - 1:
        retreat_i = max(retreat_i, min(t - 1, release_i + max(2, (t - release_i) // 5)))

    # Enforce ordering with enough room for 7 phases when possible.
    grasp_i = int(np.clip(grasp_i, 2, t - 7))
    descend_i = int(np.clip(descend_i, 1, grasp_i))
    if descend_i >= grasp_i:
        descend_i = max(1, grasp_i - 1)
    grasp_end = int(np.clip(grasp_end, grasp_i + 1, t - 5))
    z_peak_i = int(np.clip(z_peak_i, grasp_end + 1, t - 4))
    place_i = int(np.clip(place_i, z_peak_i, t - 3))
    retreat_i = int(np.clip(retreat_i, place_i + 1, t - 1))
    if place_i == z_peak_i and place_i < t - 3:
        place_i = min(place_i + 1, retreat_i - 1)

    phases = []
    for i in range(t):
        if i < descend_i:
            phases.append("approach")
        elif i < grasp_i:
            phases.append("descend")
        elif i < grasp_end:
            phases.append("grasp")
        elif i < z_peak_i:
            phases.append("lift")
        elif i < place_i:
            phases.append("carry_left")
        elif i < retreat_i:
            phases.append("place")
        else:
            phases.append("retreat")
    return phases


def estimate_phases_for_side(
    palm: np.ndarray,
    closure: np.ndarray,
    timestamps: np.ndarray,
    side: str = "left",
) -> list[str]:
    side = side.lower()
    if side in ("r", "right"):
        return estimate_phases_right(palm, closure, timestamps)
    return estimate_phases(palm, closure, timestamps)
