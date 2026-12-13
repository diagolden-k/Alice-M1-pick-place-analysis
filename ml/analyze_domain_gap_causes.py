#!/usr/bin/env python3
"""Ablate one cause at a time and measure how real/sim feature gaps move.

Causes isolated here:
  sampling  — keep every 3rd real frame (~10 Hz) with original timestamps
  command   — action-hold fraction and state-action RMSE (should ignore sampling)
  hand      — same formulas on the non-grasping hand
  direction — sign of carry vy (torso +Y is left; real carries right, sim left)
  retreat   — post-release window of 0.4 s versus the opening instant versus the retreat phase

Outputs under ml/outputs/domain_contrast/cause_experiment/.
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
from build_novel_physics_features import angular_velocity, closure_thresholds  # noqa: E402
from build_phase_features import derivatives  # noqa: E402
from dataset_io import hand_cols, joint_cols, list_episodes, load_episode  # noqa: E402
from phases import estimate_phases_for_side  # noqa: E402

OUT = ROOT / "ml" / "outputs" / "domain_contrast" / "cause_experiment"
POST_SEC = 0.40
OPEN_SEC = 0.15


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, float)
    y = np.asarray(y, int)
    m = np.isfinite(x)
    x, y = x[m], y[m]
    x1, x0 = x[y == 1], x[y == 0]
    if len(x1) < 2 or len(x0) < 2:
        return float("nan")
    sp = np.sqrt(
        ((len(x1) - 1) * np.var(x1, ddof=1) + (len(x0) - 1) * np.var(x0, ddof=1))
        / (len(x1) + len(x0) - 2)
    )
    if sp < 1e-12:
        return float("nan")
    return float((x1.mean() - x0.mean()) / sp)


def release_index(closure: np.ndarray) -> int:
    thr_lo, thr_hi = closure_thresholds(closure)
    closed = False
    for i, c in enumerate(closure):
        if c >= thr_hi:
            closed = True
        if closed and c <= thr_lo:
            return i
    return len(closure) - 1


def extract(df: pd.DataFrame, side: str) -> dict[str, float]:
    letter = side[0]
    t = df["timestamp"].to_numpy(float)
    if len(t) < 8 or np.any(np.diff(t) <= 0):
        t = np.arange(len(df), dtype=float) / 30.0
    dt = float(np.median(np.diff(t)))
    q = df[joint_cols("state", letter)].to_numpy(float)
    qa = df[joint_cols("action", letter)].to_numpy(float)
    hand = df[hand_cols("state", letter)].to_numpy(float)
    closure = np.array([hand_closure(h) for h in hand], float)

    chain = arm_chain(side)
    palms = np.zeros((len(df), 3))
    rot = np.zeros((len(df), 3, 3))
    for i, qi in enumerate(q):
        palms[i], rot[i] = forward_kinematics_palm_pose(chain, qi)
    vel, acc, _ = derivatives(palms, t)
    speed = np.linalg.norm(vel, axis=1)
    jerk = np.linalg.norm(derivatives(vel, t)[0], axis=1)
    omega = np.linalg.norm(angular_velocity(rot, t), axis=1)
    phases = np.asarray(estimate_phases_for_side(palms, closure, t, side=side))
    track = np.linalg.norm(q - qa, axis=1)
    rel = release_index(closure)

    def masked(name: str, arr: np.ndarray, mask: np.ndarray, how: str) -> float:
        sl = arr[mask] if mask.any() else arr[:0]
        if sl.size == 0:
            return float("nan")
        if how == "max":
            return float(np.max(sl))
        if how == "std":
            return float(np.std(sl))
        return float(np.mean(sl))

    n_post = max(2, int(round(POST_SEC / max(dt, 1e-6))))
    n_open = max(2, int(round(OPEN_SEC / max(dt, 1e-6))))
    post = np.zeros(len(df), dtype=bool)
    post[rel : min(len(df), rel + n_post)] = True
    opening = np.zeros(len(df), dtype=bool)
    opening[rel : min(len(df), rel + n_open)] = True
    retreat = phases == "retreat"
    carry = (phases == "carry_right") | (phases == "carry_left")
    approach = phases == "approach"
    grasp_lift = (phases == "grasp") | (phases == "lift")
    lift = phases == "lift"

    fingers = np.abs(hand[:, :4])
    finger_std = np.std(fingers, axis=1)
    step = np.linalg.norm(np.diff(qa, axis=0), axis=1)

    row = {
        "action_hold": float(np.mean(step < 1e-4)) if step.size else float("nan"),
        "track_rmse": float(np.sqrt(np.mean(track**2))),
        "approach_speed_maxabs": masked("s", speed, approach, "max"),
        "approach_track_std": masked("t", track, approach, "std"),
        "palm_jerk_rms": float(np.sqrt(np.mean(jerk**2))),
        "finger_sync_grasplift": masked("f", finger_std, grasp_lift, "mean"),
        "lift_closure_mean": masked("c", closure, lift, "mean"),
        "carry_vy_mean": masked("v", vel[:, 1], carry, "mean"),
        "post_omega_0p4s": masked("w", omega, post, "max"),
        "post_speed_0p4s": masked("s", speed, post, "max"),
        "open_omega_0p15s": masked("w", omega, opening, "max"),
        "open_speed_0p15s": masked("s", speed, opening, "max"),
        "retreat_speed_max": masked("s", speed, retreat, "max"),
        "closure_span": float(np.ptp(closure)),
        "dt": dt,
    }
    return row


def summarize(df: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    rows = []
    for feat in features:
        for cond, sub in df.groupby("condition"):
            rows.append(
                {
                    "feature": feat,
                    "condition": cond,
                    "n": int(len(sub)),
                    "mean": float(np.nanmean(sub[feat])),
                    "std": float(np.nanstd(sub[feat])),
                    "d_success_minus_fail": cohens_d(sub[feat].to_numpy(), sub["label"].to_numpy()),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, float | str | int]] = []
    for dataset, domain, grasp, idle in (
        ("1st", "real", "left", "right"),
        ("2nd", "sim", "right", "left"),
    ):
        for ep, label, path in list_episodes(dataset):
            df = load_episode(path)
            specs = [("native", df, grasp), ("idle_hand", df, idle)]
            if domain == "real":
                specs.append(("stride3", df.iloc[::3].reset_index(drop=True), grasp))
            for cond, frame, side in specs:
                rec = extract(frame, side)
                rec.update(domain=domain, episode=ep, label=label, condition=cond, side=side)
                rows.append(rec)
                if cond == "native" and domain == "real":
                    flipped = dict(rec)
                    flipped["carry_vy_mean"] = -float(rec["carry_vy_mean"])
                    flipped.update(condition="y_flip_carry", side=side)
                    rows.append(flipped)

    raw = pd.DataFrame(rows)
    raw.to_csv(OUT / "episode_features.csv", index=False)
    features = [c for c in raw.columns if c not in ("domain", "episode", "label", "condition", "side")]
    # Tag condition with domain so real_stride3 is not mixed with sim.
    raw["condition"] = raw["domain"] + "_" + raw["condition"]
    summary = summarize(raw, features)
    summary.to_csv(OUT / "cause_summary.csv", index=False)

    # Gap closure: how much stride3 moves the real mean toward the sim native mean.
    closure_rows = []
    for feat in features:
        wide = summary[summary.feature == feat].set_index("condition")
        if not {"real_native", "sim_native", "real_stride3"}.issubset(wide.index):
            continue
        real_m = float(wide.loc["real_native", "mean"])
        sim_m = float(wide.loc["sim_native", "mean"])
        ds_m = float(wide.loc["real_stride3", "mean"])
        gap = sim_m - real_m
        gap_after = sim_m - ds_m
        closure_rows.append(
            {
                "feature": feat,
                "real_mean": real_m,
                "real_stride3_mean": ds_m,
                "sim_mean": sim_m,
                "gap_sim_minus_real": gap,
                "gap_after_stride3": gap_after,
                "fraction_closed_by_stride3": float(1.0 - abs(gap_after) / abs(gap)) if abs(gap) > 1e-9 else float("nan"),
                "real_d": float(wide.loc["real_native", "d_success_minus_fail"]),
                "real_stride3_d": float(wide.loc["real_stride3", "d_success_minus_fail"]),
                "sim_d": float(wide.loc["sim_native", "d_success_minus_fail"]),
                "real_idle_d": float(wide.loc["real_idle_hand", "d_success_minus_fail"])
                if "real_idle_hand" in wide.index
                else float("nan"),
                "sim_idle_d": float(wide.loc["sim_idle_hand", "d_success_minus_fail"])
                if "sim_idle_hand" in wide.index
                else float("nan"),
            }
        )
    closure = pd.DataFrame(closure_rows)
    closure.to_csv(OUT / "stride3_gap_closure.csv", index=False)
    print(closure.to_string(index=False))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
