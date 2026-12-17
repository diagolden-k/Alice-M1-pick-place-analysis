#!/usr/bin/env python3
"""Benchmark 7 performance-improvement methods on 2nd (sim_right) data.

Evaluates baselines and proposed methods across three strict protocols:
  1. 10x repeated 6-fold Stratified CV (inner 5-fold C tuning by Balanced Accuracy)
     on the 43 original episodes (matching the PDF report exp61 protocol).
  2. Cross-scene transfer: Scene A (EP<=24, n=18) <-> Scene B (EP>=25, n=25).
  3. Augmented dataset generalization (`data2 전체 증강본`):
     Orig Dev (35) -> Orig Test (8), Aug Dev (105) -> Orig Test (8),
     and leakage-free 5-fold GroupKFold on Aug Dev (105).

Outputs saved to ``ml/outputs/sim_right/improvements/``.
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.spatial.transform import Rotation
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, recall_score, roc_auc_score
from sklearn.model_selection import GroupKFold, RepeatedStratifiedKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "viz"))
sys.path.insert(0, str(ROOT / "ml"))

DEMO_ROOT = Path(r"c:\Users\semin\Downloads\team-eros-alice-m1-demo-main\team-eros-alice-m1-demo-main")
AUG_ROOT = Path(r"c:\Users\semin\Downloads\data2 전체 증강본")
URDF_PATH = ROOT / "alice_m1_urdf" / "alice_m1_urdf" / "alice_m1.urdf"
OUT_DIR = ROOT / "ml" / "outputs" / "sim_right" / "improvements"

from alice_arm_fk import (  # noqa: E402
    RIGHT_ARM,
    arm_chain,
    forward_kinematics_palm_pose,
    hand_closure,
    joint_transform,
)
from build_novel_physics_features import (  # noqa: E402
    angular_velocity,
    closure_thresholds,
    phase_mask,
    rot_to_tilt,
)
from build_phase_features import derivatives  # noqa: E402
from dataset_io import list_episodes  # noqa: E402
from phases import estimate_phases_for_side  # noqa: E402

if (DEMO_ROOT / "src").exists():
    sys.path.insert(0, str(DEMO_ROOT / "src"))
    from features.config import FEATURE_CONFIG  # noqa: E402
    from features.extractor import extract_episode_features  # noqa: E402

    DEMO_MAPPING = json.loads((DEMO_ROOT / "config" / "column_mapping.json").read_text(encoding="utf-8"))
    DEMO_CFG = replace(
        FEATURE_CONFIG,
        hand="right",
        source="state",
        position_unit="rad",
        column_mapping=DEMO_MAPPING,
        finger_joint_suffixes=("hand_index", "hand_middle", "hand_pinky", "hand_ring"),
        opening_reference_mode="episode_tail",
        opening_reference_tail_seconds=0.5,
        opening_reference_closed_quantile=0.9,
        opening_reference_fallback_suffixes=(),
        opening_event_selection="last",
        phase_segmentation_mode="time_based",
        phase_smoothing_seconds=0.7,
        phase_grasp_hold_seconds=0.2,
        phase_transition_hold_seconds=0.1,
        pre_opening_window_seconds=0.5,
        post_opening_window_seconds=0.5,
        post_release_window_seconds=0.4,
        palm_tilt_axis="z",
        palm_motion_speed_threshold_m_s=0.03,
        palm_motion_hold_seconds=0.1,
        palm_path_min_travel_m=0.0001,
        still_speed_threshold=0.05,
        post_velocity_group="wrist_and_arm",
    )
else:
    raise FileNotFoundError(f"Demo repo not found at {DEMO_ROOT}")

DEMO_FEATS = (
    "palm_motion_onset_detected",
    "palm_motion_onset_relative_to_opening_complete_s",
    "grasp_max_hand_closure",
    "opening_palm_tilt_change_rad",
    "opening_palm_vertical_velocity_mean",
    "tracking_error_max_abs",
    "pre_opening_tracking_error_slope",
    "post_release_palm_angular_speed_max",
)

R_JCOLS = [f"observation.state.r_{j}" for j in ["sh_p", "sh_r", "sh_y", "el_p", "wr_y", "wr_p", "wr_r"]]
R_HCOLS = [f"observation.state.right_{j}" for j in ["index", "middle", "pinky", "ring", "thumb_aux", "thumb"]]
CHAIN = arm_chain("right")


def load_urdf_ranges() -> np.ndarray:
    root = ET.parse(URDF_PATH).getroot()
    names = ["r_sh_p", "r_sh_r", "r_sh_y", "r_el_p", "r_wr_y", "r_wr_p", "r_wr_r"]
    ranges = {}
    for j in root.findall("joint"):
        n = j.get("name")
        if n in names:
            lim = j.find("limit")
            ranges[n] = float(lim.get("upper")) - float(lim.get("lower"))
    return np.array([ranges[n] for n in names], dtype=float)


JOINT_RANGES = load_urdf_ranges()


def rotational_jacobian(q: np.ndarray) -> np.ndarray:
    """Analytical 3x7 rotational Jacobian for Alice M1 right arm in torso frame."""
    J_w = np.zeros((3, 7), dtype=float)
    t = np.eye(4)
    j_idx = 0
    for spec in RIGHT_ARM:
        if spec.fixed:
            t = t @ joint_transform(spec, 0.0)
        else:
            t = t @ joint_transform(spec, float(q[j_idx]))
            ax = np.asarray(spec.axis, dtype=float)
            ax = ax / max(np.linalg.norm(ax), 1e-12)
            J_w[:, j_idx] = t[:3, :3] @ ax
            j_idx += 1
    return J_w


def _find_geo_landmarks(closure: np.ndarray, t: np.ndarray) -> tuple[int, int, int]:
    """Find grasp g, opening start o, and release end e matching report p.9 logic."""
    lo, hi = float(np.min(closure)), float(np.max(closure))
    span = max(hi - lo, 1e-9)
    thr55 = lo + 0.55 * span
    thr25 = lo + 0.25 * span

    g_hits = np.flatnonzero(closure >= thr55)
    g = int(g_hits[0]) if len(g_hits) else int(np.argmax(closure))

    e_hits = np.flatnonzero((np.arange(len(closure)) > g) & (closure <= thr25))
    e = int(e_hits[0]) if len(e_hits) else len(closure) - 1

    # Highest closure in [g, e], lowest closure in [e, e+1.5s], last time >= 90%
    max_c = float(np.max(closure[g : e + 1]))
    e_end = int(np.searchsorted(t, t[e] + 1.5, side="right"))
    min_c = float(np.min(closure[e : max(e + 1, e_end)]))
    thr90 = min_c + 0.90 * max(max_c - min_c, 1e-9)
    o_cands = np.flatnonzero((np.arange(len(closure)) >= g) & (np.arange(len(closure)) <= e) & (closure >= thr90))
    o = int(o_cands[-1]) if len(o_cands) else max(g, e - 1)
    return g, o, e


def extract_all_features_for_csv(path: Path) -> dict[str, float]:
    """Extract sim_right, report-inspired URDF physics, relative ratios, and demo features."""
    df = pd.read_csv(path)
    t = df["timestamp"].to_numpy(float)
    if len(t) > 1 and np.any(np.diff(t) <= 0):
        t = np.arange(len(df), dtype=float) / 9.31

    q = df[R_JCOLS].to_numpy(float)
    hand = df[R_HCOLS].to_numpy(float)
    closure = np.array([hand_closure(h) for h in hand], float)

    palms = np.zeros((len(df), 3), float)
    R_raw = np.zeros((len(df), 3, 3), float)
    tip_raw = np.zeros(len(df), float)
    for i, qi in enumerate(q):
        p, Ri = forward_kinematics_palm_pose(CHAIN, qi)
        palms[i] = p
        R_raw[i] = Ri
        tip_raw[i], _, _ = rot_to_tilt(Ri)

    # 1. Raw-timestamp (non-oversmoothed) kinematics + sim_right keys
    v_raw, _, _ = derivatives(palms, t)
    speed_raw = np.linalg.norm(v_raw, axis=1)
    w_raw = angular_velocity(R_raw, t)
    wmag_raw = np.linalg.norm(w_raw, axis=1)
    phases = np.asarray(estimate_phases_for_side(palms, closure, t, side="right"))

    m_app = phase_mask(phases, "approach")
    m_carry = phase_mask(phases, "carry_left")
    m_place = phase_mask(phases, "place")

    # 2. Resampled 10 Hz + 3 Hz LPF + 7-pt 3rd-order Savitzky-Golay (matching report p.9)
    dt_uni = 0.1
    t_uni = np.arange(t[0], t[-1] + 1e-9, dt_uni)
    q_uni = np.column_stack([np.interp(t_uni, t, q[:, j]) for j in range(7)])
    c_uni = np.interp(t_uni, t, closure)
    fs = 10.0
    if len(t_uni) >= 15:
        b, a = butter(2, 3.0 / (0.5 * fs), btype="low")
        q_filt = filtfilt(b, a, q_uni, axis=0)
    else:
        q_filt = q_uni.copy()

    win_sg = min(7, len(t_uni) if len(t_uni) % 2 == 1 else len(t_uni) - 1)
    if win_sg >= 5:
        dq_filt = savgol_filter(q_filt, window_length=win_sg, polyorder=3, deriv=1, delta=dt_uni, axis=0)
    else:
        dq_filt = np.gradient(q_filt, dt_uni, axis=0)

    palms_f = np.zeros((len(t_uni), 3), float)
    R_f = np.zeros((len(t_uni), 3, 3), float)
    for i, qi in enumerate(q_filt):
        p, Ri = forward_kinematics_palm_pose(CHAIN, qi)
        palms_f[i] = p
        R_f[i] = Ri

    if win_sg >= 5:
        v_f = savgol_filter(palms_f, window_length=win_sg, polyorder=3, deriv=1, delta=dt_uni, axis=0)
    else:
        v_f = np.gradient(palms_f, dt_uni, axis=0)

    # Angular velocity on filtered R_f via central log map
    w_f = angular_velocity(R_f, t_uni)
    wmag_f = np.linalg.norm(w_f, axis=1)

    g, o, e = _find_geo_landmarks(c_uni, t_uni)

    # Hold window H: [g+0.5s, o-0.2s]
    h_mask = (t_uni >= t_uni[g] + 0.5) & (t_uni <= t_uni[o] - 0.2)
    if h_mask.sum() < 4:
        h_mask = (np.arange(len(t_uni)) >= g) & (np.arange(len(t_uni)) <= max(g + 3, o))

    # C: hold_elbow_wrist correlation
    a_norm = np.abs(dq_filt[h_mask]) / JOINT_RANGES[None, :]
    elbow_sig = a_norm[:, 3]
    wrist_sig = np.sqrt(np.sum(a_norm[:, 4:7] ** 2, axis=1))
    if np.std(elbow_sig) > 1e-12 and np.std(wrist_sig) > 1e-12:
        c_elbow_wrist = float(np.corrcoef(elbow_sig, wrist_sig)[0, 1])
    else:
        c_elbow_wrist = 0.0

    # K: hold_cancel via analytical rotational Jacobian J_w
    num_sum = 0.0
    den_sum = 0.0
    for idx in np.flatnonzero(h_mask):
        Jw = rotational_jacobian(q_filt[idx])
        bj = Jw * dq_filt[idx][None, :]  # (3, 7)
        num_sum += float(np.linalg.norm(np.sum(bj, axis=1)))
        den_sum += float(np.sum(np.linalg.norm(bj, axis=0)))
    k_cancel = 1.0 - (num_sum / den_sum) if den_sum > 1e-12 else 0.0

    # A: axial_roll_transfer over [g, o]
    Rg_T_ez = R_f[g].T @ np.array([0.0, 0.0, 1.0])
    u_vec = np.einsum("nij,j->ni", R_f, Rg_T_ez)  # (N, 3)
    go_mask = (np.arange(len(t_uni)) >= g) & (np.arange(len(t_uni)) <= o)
    axial_roll = float(np.sum(np.abs(np.sum(w_f[go_mask] * u_vec[go_mask], axis=1))) * dt_uni)

    # V: pre_tilt_speed in [o-0.5s, o]
    p_mask = (t_uni >= t_uni[o] - 0.5) & (t_uni <= t_uni[o])
    if not p_mask.any():
        p_mask[o] = True
    cross_wu = np.cross(w_f[p_mask], u_vec[p_mask])
    pre_tilt_speed = float(np.sqrt(np.mean(np.sum(cross_wu**2, axis=1))))

    # W: release_residual_w at o
    release_w = float(wmag_f[o])

    # E: release_trans_energy over [o, e] in mJ/kg
    oe_mask = (np.arange(len(t_uni)) >= o) & (np.arange(len(t_uni)) <= max(o, e))
    trans_energy = float(0.5 * np.mean(np.sum(v_f[oe_mask] ** 2, axis=1)) * 1000.0)

    # Relative tilt at opening (angle between R(o) ez and R(g) ez) in degrees
    cos_rel = float(np.clip(np.dot(R_f[o] @ np.array([0.0, 0.0, 1.0]), R_f[g] @ np.array([0.0, 0.0, 1.0])), -1.0, 1.0))
    rel_tilt_deg = float(np.degrees(np.arccos(cos_rel)))

    # 3. Raw-timestamp (non-oversmoothed) relative ratios (Method 3)
    g_r, o_r, e_r = _find_geo_landmarks(closure, t)
    hold_r = (t >= t[g_r] + 0.3) & (t <= t[o_r] - 0.2)
    if not hold_r.any():
        hold_r = (np.arange(len(t)) >= g_r) & (np.arange(len(t)) <= max(g_r, o_r))
    rel_win = (t >= t[o_r] - 0.1) & (t <= t[o_r] + 0.4)
    if not rel_win.any():
        rel_win[o_r] = True
    omega_hold_med = float(np.median(wmag_raw[hold_r]))
    omega_rel_max = float(np.max(wmag_raw[rel_win]))
    omega_rel_over_hold = omega_rel_max / max(omega_hold_med, 1e-4)

    speed_carry_med = float(np.median(speed_raw[m_carry])) if m_carry.any() else float(np.median(speed_raw[hold_r]))
    speed_place_mean = float(np.mean(speed_raw[m_place])) if m_place.any() else float(np.mean(speed_raw[rel_win]))
    speed_place_over_carry = speed_place_mean / max(speed_carry_med, 1e-4)

    c_max_hold = float(np.max(closure[hold_r]))
    c_end = float(np.median(closure[-max(3, int(round(0.5 * 9.31))):]))
    closure_drop_ratio = (c_max_hold - c_end) / max(c_max_hold, 1e-4)

    # Raw fall window [e_r, e_r + 0.5s]
    fall_r = (t >= t[e_r]) & (t <= t[e_r] + 0.5)
    if not fall_r.any():
        fall_r[e_r] = True
    raw_fall_omega_max = float(np.max(wmag_raw[fall_r]))
    raw_fall_vz_min = float(np.min(v_raw[fall_r, 2]))

    # Carry/cube features
    cube_tip_delta_carry = float(tip_raw[m_carry][-1] - tip_raw[m_carry][0]) if m_carry.sum() >= 2 else 0.0
    cube_omega_carry_mean = float(np.mean(wmag_raw[m_carry])) if m_carry.any() else 0.0
    cube_omega_carry_rms = float(np.sqrt(np.mean(wmag_raw[m_carry] ** 2))) if m_carry.any() else 0.0
    cube_omega_carry_max = float(np.max(wmag_raw[m_carry])) if m_carry.any() else 0.0
    cube_speed_release = float(speed_raw[e_r])

    out: dict[str, float] = {
        # sim_right
        "approach_speed_maxabs": float(np.max(np.abs(speed_raw[m_app]))) if m_app.any() else float(np.max(speed_raw[: max(1, g_r)])),
        "novel_omega_place_maxabs": float(np.max(np.abs(wmag_raw[m_place]))) if m_place.any() else omega_rel_max,
        "cube_tip_delta_carry": cube_tip_delta_carry,
        "cube_omega_carry_mean": cube_omega_carry_mean,
        "cube_omega_carry_rms": cube_omega_carry_rms,
        "cube_omega_carry_max": cube_omega_carry_max,
        "cube_speed_release": cube_speed_release,
        # report-inspired physics
        "rep_rel_tilt_deg": rel_tilt_deg,
        "rep_hold_elbow_wrist": c_elbow_wrist,
        "rep_hold_cancel": k_cancel,
        "rep_axial_roll": axial_roll,
        "rep_pre_tilt_speed": pre_tilt_speed,
        "rep_release_residual_w": release_w,
        "rep_release_trans_energy": trans_energy,
        # raw non-oversmoothed relative ratios
        "raw_omega_rel_over_hold": omega_rel_over_hold,
        "raw_speed_place_over_carry": speed_place_over_carry,
        "raw_closure_drop_ratio": closure_drop_ratio,
        "raw_fall_omega_max": raw_fall_omega_max,
        "raw_fall_vz_min": raw_fall_vz_min,
    }
    out.update(extract_episode_features(path, DEMO_CFG, feature_names=DEMO_FEATS))
    return out


def make_logreg_pipeline(C: float = 1.0, balanced: bool = True) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=C, class_weight="balanced" if balanced else None, max_iter=2000, random_state=0)),
        ]
    )


def tune_and_predict_logreg(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    best_C, best_ba = 1.0, -1.0
    for C in (0.01, 0.1, 0.5, 1.0, 10.0):
        bas = []
        for itr, iva in inner.split(X_tr, y_tr):
            p = make_logreg_pipeline(C=C, balanced=True)
            p.fit(X_tr[itr], y_tr[itr])
            bas.append(balanced_accuracy_score(y_tr[iva], p.predict(X_tr[iva])))
        mba = float(np.mean(bas))
        if mba > best_ba:
            best_ba, best_C = mba, C
    model = make_logreg_pipeline(C=best_C, balanced=True)
    model.fit(X_tr, y_tr)
    return model.predict(X_te), model.predict_proba(X_te)[:, 1]


def tune_and_predict_rbf(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    best_C, best_ba = 1.0, -1.0
    for C in (0.1, 0.5, 1.0, 3.0, 10.0):
        bas = []
        for itr, iva in inner.split(X_tr, y_tr):
            p = Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("clf", SVC(C=C, kernel="rbf", class_weight="balanced", probability=True, random_state=0)),
                ]
            )
            p.fit(X_tr[itr], y_tr[itr])
            bas.append(balanced_accuracy_score(y_tr[iva], p.predict(X_tr[iva])))
        mba = float(np.mean(bas))
        if mba > best_ba:
            best_ba, best_C = mba, C
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(C=best_C, kernel="rbf", class_weight="balanced", probability=True, random_state=0)),
        ]
    )
    model.fit(X_tr, y_tr)
    return model.predict(X_te), model.predict_proba(X_te)[:, 1]


def predict_soft_ensemble(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    _, p_lr = tune_and_predict_logreg(X_tr, y_tr, X_te)
    _, p_svm = tune_and_predict_rbf(X_tr, y_tr, X_te)
    et = ExtraTreesClassifier(n_estimators=200, max_depth=2, min_samples_leaf=4, class_weight="balanced", random_state=0)
    et.fit(X_tr, y_tr)
    p_et = et.predict_proba(X_te)[:, 1]
    prob = 0.45 * p_lr + 0.35 * p_svm + 0.20 * p_et
    return (prob >= 0.5).astype(int), prob


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    if len(x1) < 2 or len(x0) < 2:
        return 0.0
    sp = np.sqrt(((len(x1) - 1) * np.var(x1, ddof=1) + (len(x0) - 1) * np.var(x0, ddof=1)) / (len(x1) + len(x0) - 2))
    return float((np.mean(x1) - np.mean(x0)) / sp) if sp > 1e-12 else 0.0


def nested_greedy_predict(
    df_all: pd.DataFrame, pool_cols: list[str], tr_idx: np.ndarray, te_idx: np.ndarray, max_k: int = 3
) -> tuple[np.ndarray, np.ndarray]:
    """Select k<=3 uncorrelated strong features strictly inside tr_idx, then predict te_idx."""
    X_pool_tr = df_all.iloc[tr_idx][pool_cols].to_numpy(float)
    y_tr = df_all.iloc[tr_idx]["label"].to_numpy(int)

    # Rank by |d| inside training fold
    ranked = sorted(
        [(c, abs(cohens_d(X_pool_tr[:, i], y_tr))) for i, c in enumerate(pool_cols)],
        key=lambda x: x[1],
        reverse=True,
    )
    chosen: list[str] = []
    for c, _ in ranked:
        if not chosen:
            chosen.append(c)
        else:
            corr = max(abs(float(np.corrcoef(df_all.iloc[tr_idx][c], df_all.iloc[tr_idx][prev])[0, 1])) for prev in chosen)
            if np.isfinite(corr) and corr < 0.72:
                chosen.append(c)
        if len(chosen) >= 8:
            break

    # Greedy forward selection by inner 5-fold BA up to max_k
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
    selected: list[str] = []
    best_overall_ba = -1.0
    for _ in range(max_k):
        best_cand, best_cand_ba = None, best_overall_ba
        for c in chosen:
            if c in selected:
                continue
            cand_cols = selected + [c]
            Xc = df_all.iloc[tr_idx][cand_cols].to_numpy(float)
            bas = []
            for itr, iva in inner.split(Xc, y_tr):
                p = make_logreg_pipeline(C=0.5, balanced=True)
                p.fit(Xc[itr], y_tr[itr])
                bas.append(balanced_accuracy_score(y_tr[iva], p.predict(Xc[iva])))
            mba = float(np.mean(bas))
            if mba > best_cand_ba + 1e-4:
                best_cand_ba, best_cand = mba, c
        if best_cand is None:
            break
        selected.append(best_cand)
        best_overall_ba = best_cand_ba

    if not selected:
        selected = [chosen[0]]
    return tune_and_predict_logreg(
        df_all.iloc[tr_idx][selected].to_numpy(float),
        y_tr,
        df_all.iloc[te_idx][selected].to_numpy(float),
    )


def evaluate_10x6_cv(
    df_orig: pd.DataFrame,
    name: str,
    cols: list[str] | None,
    mode: str = "logreg",
    aux_cols: list[str] | None = None,
    pool_cols: list[str] | None = None,
) -> dict[str, float]:
    y = df_orig["label"].to_numpy(int)
    bas, accs, rec1s, rec0s, aucs, covs = [], [], [], [], [], []
    for rep in range(10):
        skf = StratifiedKFold(n_splits=6, shuffle=True, random_state=rep)
        oof_pred = np.zeros(len(y), dtype=int)
        oof_prob = np.zeros(len(y), dtype=float)
        decided = np.ones(len(y), dtype=bool)
        for tr, te in skf.split(df_orig, y):
            if mode == "logreg":
                pred, prob = tune_and_predict_logreg(df_orig.iloc[tr][cols].to_numpy(float), y[tr], df_orig.iloc[te][cols].to_numpy(float))
            elif mode == "rbf":
                pred, prob = tune_and_predict_rbf(df_orig.iloc[tr][cols].to_numpy(float), y[tr], df_orig.iloc[te][cols].to_numpy(float))
            elif mode == "ensemble":
                pred, prob = predict_soft_ensemble(df_orig.iloc[tr][cols].to_numpy(float), y[tr], df_orig.iloc[te][cols].to_numpy(float))
            elif mode == "nested":
                assert pool_cols is not None
                pred, prob = nested_greedy_predict(df_orig, pool_cols, tr, te, max_k=3)
            elif mode == "two_stage":
                assert aux_cols is not None
                pred1, prob1 = tune_and_predict_logreg(df_orig.iloc[tr][cols].to_numpy(float), y[tr], df_orig.iloc[te][cols].to_numpy(float))
                _, prob2 = tune_and_predict_logreg(df_orig.iloc[tr][aux_cols].to_numpy(float), y[tr], df_orig.iloc[te][aux_cols].to_numpy(float))
                uncertain = np.abs(prob1 - 0.5) < 0.15
                prob = np.where(uncertain, 0.5 * prob1 + 0.5 * prob2, prob1)
                pred = (prob >= 0.5).astype(int)
            elif mode == "abstain":
                pred, prob = tune_and_predict_logreg(df_orig.iloc[tr][cols].to_numpy(float), y[tr], df_orig.iloc[te][cols].to_numpy(float))
                decided[te] = np.abs(prob - 0.5) >= 0.12
            else:
                raise ValueError(mode)
            oof_pred[te] = pred
            oof_prob[te] = prob

        mask = decided
        covs.append(float(np.mean(mask)))
        bas.append(float(balanced_accuracy_score(y[mask], oof_pred[mask])))
        accs.append(float(accuracy_score(y[mask], oof_pred[mask])))
        rec1s.append(float(recall_score(y[mask], oof_pred[mask], pos_label=1)))
        rec0s.append(float(recall_score(y[mask], oof_pred[mask], pos_label=0)))
        aucs.append(float(roc_auc_score(y[mask], oof_prob[mask])))

    return {
        "method": name,
        "cv_ba_med": float(np.median(bas)),
        "cv_ba_mean": float(np.mean(bas)),
        "cv_acc_med": float(np.median(accs)),
        "cv_rec1_med": float(np.median(rec1s)),
        "cv_rec0_med": float(np.median(rec0s)),
        "cv_auc_med": float(np.median(aucs)),
        "cv_cov_med": float(np.median(covs)),
    }


def evaluate_scene_transfer(
    df_orig: pd.DataFrame,
    cols: list[str] | None,
    mode: str = "logreg",
    aux_cols: list[str] | None = None,
    pool_cols: list[str] | None = None,
) -> dict[str, float]:
    A = df_orig["episode"].to_numpy(int) <= 24
    B = ~A
    y = df_orig["label"].to_numpy(int)

    def _run(tr_mask: np.ndarray, te_mask: np.ndarray) -> tuple[float, float]:
        tr_idx = np.flatnonzero(tr_mask)
        te_idx = np.flatnonzero(te_mask)
        dec = np.ones(len(te_idx), dtype=bool)
        if mode == "logreg":
            pred, _ = tune_and_predict_logreg(df_orig.iloc[tr_idx][cols].to_numpy(float), y[tr_idx], df_orig.iloc[te_idx][cols].to_numpy(float))
        elif mode == "rbf":
            pred, _ = tune_and_predict_rbf(df_orig.iloc[tr_idx][cols].to_numpy(float), y[tr_idx], df_orig.iloc[te_idx][cols].to_numpy(float))
        elif mode == "ensemble":
            pred, _ = predict_soft_ensemble(df_orig.iloc[tr_idx][cols].to_numpy(float), y[tr_idx], df_orig.iloc[te_idx][cols].to_numpy(float))
        elif mode == "nested":
            assert pool_cols is not None
            pred, _ = nested_greedy_predict(df_orig, pool_cols, tr_idx, te_idx, max_k=3)
        elif mode == "two_stage":
            assert aux_cols is not None
            _, p1 = tune_and_predict_logreg(df_orig.iloc[tr_idx][cols].to_numpy(float), y[tr_idx], df_orig.iloc[te_idx][cols].to_numpy(float))
            _, p2 = tune_and_predict_logreg(df_orig.iloc[tr_idx][aux_cols].to_numpy(float), y[tr_idx], df_orig.iloc[te_idx][aux_cols].to_numpy(float))
            prob = np.where(np.abs(p1 - 0.5) < 0.15, 0.5 * p1 + 0.5 * p2, p1)
            pred = (prob >= 0.5).astype(int)
        elif mode == "abstain":
            pred, prob = tune_and_predict_logreg(df_orig.iloc[tr_idx][cols].to_numpy(float), y[tr_idx], df_orig.iloc[te_idx][cols].to_numpy(float))
            dec = np.abs(prob - 0.5) >= 0.12
        else:
            raise ValueError(mode)
        if dec.sum() == 0:
            return float("nan"), 0.0
        return float(balanced_accuracy_score(y[te_idx][dec], pred[dec])), float(np.mean(dec))

    ba_ab, cov_ab = _run(A, B)
    ba_ba, cov_ba = _run(B, A)
    return {"scene_AB_ba": ba_ab, "scene_BA_ba": ba_ba, "scene_mean_ba": float(np.nanmean([ba_ab, ba_ba]))}


def evaluate_aug(
    orig_dev: pd.DataFrame,
    aug_dev: pd.DataFrame,
    orig_test: pd.DataFrame,
    cols: list[str] | None,
    mode: str = "logreg",
    aux_cols: list[str] | None = None,
    pool_cols: list[str] | None = None,
) -> dict[str, float]:
    y_od = orig_dev["label"].to_numpy(int)
    y_ad = aug_dev["label"].to_numpy(int)
    y_ot = orig_test["label"].to_numpy(int)
    g_ad = aug_dev["episode"].to_numpy(int)

    def _fit_pred(tr_df: pd.DataFrame, te_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        ytr = tr_df["label"].to_numpy(int)
        if mode == "logreg":
            return tune_and_predict_logreg(tr_df[cols].to_numpy(float), ytr, te_df[cols].to_numpy(float))
        if mode == "rbf":
            return tune_and_predict_rbf(tr_df[cols].to_numpy(float), ytr, te_df[cols].to_numpy(float))
        if mode == "ensemble":
            return predict_soft_ensemble(tr_df[cols].to_numpy(float), ytr, te_df[cols].to_numpy(float))
        if mode == "nested":
            assert pool_cols is not None
            comb = pd.concat([tr_df, te_df], ignore_index=True)
            return nested_greedy_predict(comb, pool_cols, np.arange(len(tr_df)), np.arange(len(tr_df), len(comb)), max_k=3)
        if mode == "two_stage":
            assert aux_cols is not None
            _, p1 = tune_and_predict_logreg(tr_df[cols].to_numpy(float), ytr, te_df[cols].to_numpy(float))
            _, p2 = tune_and_predict_logreg(tr_df[aux_cols].to_numpy(float), ytr, te_df[aux_cols].to_numpy(float))
            prob = np.where(np.abs(p1 - 0.5) < 0.15, 0.5 * p1 + 0.5 * p2, p1)
            return (prob >= 0.5).astype(int), prob
        if mode == "abstain":
            return tune_and_predict_logreg(tr_df[cols].to_numpy(float), ytr, te_df[cols].to_numpy(float))
        raise ValueError(mode)

    pred_od, prob_od = _fit_pred(orig_dev, orig_test)
    pred_ad, prob_ad = _fit_pred(aug_dev, orig_test)
    if mode == "abstain":
        d_od = np.abs(prob_od - 0.5) >= 0.12
        d_ad = np.abs(prob_ad - 0.5) >= 0.12
        ba_od = float(balanced_accuracy_score(y_ot[d_od], pred_od[d_od])) if d_od.any() else float("nan")
        ba_ad = float(balanced_accuracy_score(y_ot[d_ad], pred_ad[d_ad])) if d_ad.any() else float("nan")
    else:
        ba_od = float(balanced_accuracy_score(y_ot, pred_od))
        ba_ad = float(balanced_accuracy_score(y_ot, pred_ad))

    gkf = GroupKFold(n_splits=5)
    g_preds = np.zeros(len(aug_dev), dtype=int)
    g_probs = np.zeros(len(aug_dev), dtype=float)
    for tr, te in gkf.split(aug_dev, y_ad, g_ad):
        pr, pb = _fit_pred(aug_dev.iloc[tr], aug_dev.iloc[te])
        g_preds[te] = pr
        g_probs[te] = pb
    if mode == "abstain":
        dg = np.abs(g_probs - 0.5) >= 0.12
        gkf_ba = float(balanced_accuracy_score(y_ad[dg], g_preds[dg])) if dg.any() else float("nan")
    else:
        gkf_ba = float(balanced_accuracy_score(y_ad, g_preds))

    return {
        "orig35_to_test8_ba": ba_od,
        "aug105_to_test8_ba": ba_ad,
        "aug_group5_ba": gkf_ba,
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Extracting features on 43 original episodes...")
    orig_rows = []
    for ep, lbl, p in list_episodes("2nd"):
        row = {"episode": int(ep), "label": int(lbl)}
        row.update(extract_all_features_for_csv(Path(p)))
        orig_rows.append(row)
    orig_df = pd.DataFrame(orig_rows).sort_values("episode").reset_index(drop=True)

    print("Extracting features on augmented dev (105) + test (24)...")
    aug_rows = []
    for split_name in ("development", "test"):
        for lbl_name, lbl in [("success", 1), ("fail", 0)]:
            for p in sorted((AUG_ROOT / split_name / lbl_name).glob("*.csv")):
                if p.name.startswith("._"):
                    continue
                m = re.search(r"episode_(\d+)_aug(\d+)", p.name)
                row = {"split": split_name, "episode": int(m.group(1)), "aug": int(m.group(2)), "label": lbl}
                row.update(extract_all_features_for_csv(p))
                aug_rows.append(row)
    aug_df = pd.DataFrame(aug_rows)
    aug_dev = aug_df[aug_df["split"] == "development"].reset_index(drop=True)
    dev_eps = set(aug_dev["episode"].unique())
    test_eps = set(aug_df[aug_df["split"] == "test"]["episode"].unique())
    orig_dev = orig_df[orig_df["episode"].isin(dev_eps)].reset_index(drop=True)
    orig_test = orig_df[orig_df["episode"].isin(test_eps)].reset_index(drop=True)

    all_pool = [
        c for c in orig_df.columns
        if c not in ("episode", "label") and orig_df[c].notna().all() and np.isfinite(orig_df[c]).all()
    ]

    M2_COLS = [
        "rep_rel_tilt_deg",
        "rep_hold_cancel",
        "rep_axial_roll",
        "palm_motion_onset_detected",
        "palm_motion_onset_relative_to_opening_complete_s",
    ]
    M4_COLS = [
        "rep_hold_elbow_wrist",
        "pre_opening_tracking_error_slope",
        "palm_motion_onset_detected",
        "palm_motion_onset_relative_to_opening_complete_s",
    ]

    METHODS = [
        ("B0_sim_right_cube5", ["cube_tip_delta_carry", "cube_omega_carry_mean", "cube_omega_carry_rms", "cube_omega_carry_max", "cube_speed_release"], "logreg", None, None),
        ("B1_sim_right_best2", ["approach_speed_maxabs", "novel_omega_place_maxabs"], "logreg", None, None),
        ("B2_report_base2_repro", ["rep_rel_tilt_deg", "grasp_max_hand_closure"], "logreg", None, None),
        ("M1_onset_timing_pair", ["palm_motion_onset_detected", "palm_motion_onset_relative_to_opening_complete_s", "grasp_max_hand_closure", "opening_palm_tilt_change_rad"], "logreg", None, None),
        ("M2_scene_invariant_physics", M2_COLS, "logreg", None, None),
        ("M3_raw_impulse_ratios", ["raw_omega_rel_over_hold", "raw_speed_place_over_carry", "rep_rel_tilt_deg", "raw_closure_drop_ratio"], "logreg", None, None),
        ("M4_control_coord_plus_onset", M4_COLS, "logreg", None, None),
        ("M5a_nonlinear_rbf_on_M2", M2_COLS, "rbf", None, None),
        ("M5b_soft_ensemble_on_M2", M2_COLS, "ensemble", None, None),
        ("M6a_two_stage_M2_plus_M4", M2_COLS, "two_stage", M4_COLS, None),
        ("M6b_abstain_on_M2", M2_COLS, "abstain", None, None),
        ("M7_nested_greedy_pool", None, "nested", None, all_pool),
    ]

    results = []
    for name, cols, mode, aux, pool in METHODS:
        r_cv = evaluate_10x6_cv(orig_df, name, cols, mode=mode, aux_cols=aux, pool_cols=pool)
        r_sc = evaluate_scene_transfer(orig_df, cols, mode=mode, aux_cols=aux, pool_cols=pool)
        r_ag = evaluate_aug(orig_dev, aug_dev, orig_test, cols, mode=mode, aux_cols=aux, pool_cols=pool)
        row = {**r_cv, **r_sc, **r_ag}
        results.append(row)
        print(
            f"{name:28s} | 6f-BA={row['cv_ba_med']:.3f} AUC={row['cv_auc_med']:.3f} cov={row['cv_cov_med']:.2f} "
            f"| Scene A->B={row['scene_AB_ba']:.3f} B->A={row['scene_BA_ba']:.3f} (mean={row['scene_mean_ba']:.3f}) "
            f"| AugGrp5={row['aug_group5_ba']:.3f} Orig->Test8={row['orig35_to_test8_ba']:.3f} Aug->Test8={row['aug105_to_test8_ba']:.3f}"
        )

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "improvement_benchmark.csv", index=False)
    orig_df.to_csv(OUT_DIR / "all_43_features_merged.csv", index=False)
    (OUT_DIR / "improvement_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved outputs to {OUT_DIR}")


if __name__ == "__main__":
    main()
