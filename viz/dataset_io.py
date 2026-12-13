"""Dataset discovery + schema normalization for Alice M1 CSV episodes.

1st data (real, left-hand task):
  columns like ``state.l_sh_p``, ``state.l_hand_index``, ...

2nd data (simulation, right-hand task):
  columns like ``observation.state.l_sh_p``, ``observation.state.right_index``,
  ``observation.state.right_thumb``, ``observation.state.right_thumb_aux``, ...
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from alice_arm_fk import ARM_JOINT_NAMES, HAND_JOINT_NAMES

ROOT = Path(__file__).resolve().parents[1]

DatasetId = Literal["1st", "2nd"]

DATA_ROOTS: dict[DatasetId, Path] = {
    "1st": ROOT / "26_2_machinelearning_1st_data" / "26_2_machinelearning_1st_data",
    "2nd": ROOT
    / "26_2_machinelearning_2nd_data"
    / "26_2_machinelearning_2nd_data"
    / "data",
}

# Empirically ~30 Hz (1st) vs ~9.31 Hz (2nd). Prefer per-episode timestamps.
NOMINAL_FPS: dict[DatasetId, float] = {"1st": 30.0, "2nd": 9.31}

# Active arm for the pick-and-place task in each dataset.
DEFAULT_SIDE: dict[DatasetId, str] = {"1st": "left", "2nd": "right"}


def data_root(dataset: DatasetId | str) -> Path:
    ds = _canon_dataset(dataset)
    root = DATA_ROOTS[ds]
    if not root.exists():
        raise FileNotFoundError(f"Dataset root missing: {root}")
    return root


def _canon_dataset(dataset: DatasetId | str) -> DatasetId:
    ds = str(dataset).lower().strip()
    if ds in ("1", "1st", "first", "real", "left"):
        return "1st"
    if ds in ("2", "2nd", "second", "sim", "simulation", "right"):
        return "2nd"
    raise ValueError(f"Unknown dataset id: {dataset!r} (expected '1st' or '2nd')")


def detect_schema(columns: list[str] | pd.Index) -> str:
    cols = set(map(str, columns))
    if any(c.startswith("observation.state.") for c in cols):
        return "2nd"
    if any(c.startswith("state.l_sh_") or c.startswith("state.r_sh_") for c in cols):
        return "1st"
    raise ValueError("Unrecognized episode CSV schema")


def _hand_src_name(side_long: str, hand_joint: str) -> str:
    """Map canonical hand joint → 2nd-data column suffix."""
    # 1st: l_hand_index / l_hand_thumb_y / l_hand_thumb_p
    # 2nd: left_index / left_thumb / left_thumb_aux
    # Thumb names are not in the metadata. Course note: thumb_y (rotation) lines up
    # with thumb_aux, thumb_p (bend) lines up with thumb. Arm joints keep their names.
    mapping = {
        "hand_index": f"{side_long}_index",
        "hand_middle": f"{side_long}_middle",
        "hand_pinky": f"{side_long}_pinky",
        "hand_ring": f"{side_long}_ring",
        "hand_thumb_y": f"{side_long}_thumb_aux",
        "hand_thumb_p": f"{side_long}_thumb",
    }
    return mapping[hand_joint]


def normalize_episode_df(df: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with 1st-data column names (state.*/action.*)."""
    schema = detect_schema(df.columns)
    if schema == "1st":
        return df.copy()

    out = pd.DataFrame(index=df.index)
    for meta in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        if meta in df.columns:
            out[meta] = df[meta]

    for side, side_long in (("l", "left"), ("r", "right")):
        for jname in ARM_JOINT_NAMES:
            for src_pref, dst_pref in (("observation.state", "state"), ("action", "action")):
                src = f"{src_pref}.{side}_{jname}"
                dst = f"{dst_pref}.{side}_{jname}"
                if src not in df.columns:
                    raise KeyError(f"Missing arm column {src}")
                out[dst] = df[src]
        for hname in HAND_JOINT_NAMES:
            src_suffix = _hand_src_name(side_long, hname)
            for src_pref, dst_pref in (("observation.state", "state"), ("action", "action")):
                src = f"{src_pref}.{src_suffix}"
                dst = f"{dst_pref}.{side}_{hname}"
                if src not in df.columns:
                    raise KeyError(f"Missing hand column {src}")
                out[dst] = df[src]
    return out


def find_episode_csv(episode: int, dataset: DatasetId | str = "1st") -> Path:
    root = data_root(dataset)
    name = f"episode_{int(episode):06d}.csv"
    for split in ("success", "fail"):
        path = root / split / name
        if path.exists():
            return path
    raise FileNotFoundError(f"Episode CSV not found: {name} under {root}")


def list_episodes(dataset: DatasetId | str = "1st") -> list[tuple[int, int, Path]]:
    """Return sorted (episode, label, path) with label 1=success, 0=fail."""
    root = data_root(dataset)
    rows: list[tuple[int, int, Path]] = []
    for split, label in (("success", 1), ("fail", 0)):
        for path in sorted((root / split).glob("episode_*.csv")):
            ep = int(path.stem.split("_")[1])
            rows.append((ep, label, path))
    return sorted(rows, key=lambda x: x[0])


def joint_cols(prefix: str, side: str) -> list[str]:
    side = side[0].lower()
    return [f"{prefix}.{side}_{name}" for name in ARM_JOINT_NAMES]


def hand_cols(prefix: str, side: str) -> list[str]:
    side = side[0].lower()
    return [f"{prefix}.{side}_{name}" for name in HAND_JOINT_NAMES]


def load_episode(
    path: Path,
    source: str = "state",
    stride: int = 1,
    *,
    normalize: bool = True,
) -> pd.DataFrame:
    df = pd.read_csv(path)
    if normalize:
        df = normalize_episode_df(df)
    if stride > 1:
        df = df.iloc[::stride].reset_index(drop=True)

    needed: list[str] = []
    for side in ("l", "r"):
        needed.extend(joint_cols(source, side))
        needed.extend(hand_cols(source, side))
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns in {path.name}: {missing[:5]}...")
    return df


def episode_timestamps(df: pd.DataFrame, nominal_fps: float | None = None) -> np.ndarray:
    """Monotonic timestamps in seconds (fallback to nominal fps index)."""
    if "timestamp" in df.columns:
        t = df["timestamp"].to_numpy(dtype=float)
        if len(t) > 1 and np.all(np.diff(t) > 0):
            return t
    fps = float(nominal_fps) if nominal_fps and nominal_fps > 0 else 30.0
    return np.arange(len(df), dtype=float) / fps


# Command style, not the sample clock.
# Real teleop writes a new arm target every frame and the measured joints
# stay close to it (max state-action RMSE 0.042–0.069 rad).
# Sim holds the same target for long stretches (17–47% of steps) and the
# measured joints sit far from that target (RMSE 0.151–0.285 rad).
# Both gaps remain if real logs are kept only every 3rd frame, so this is
# not a restatement of 30 Hz vs 9.3 Hz. Either hand can be the moving one.
ACTION_HOLD_EPS = 1e-4
SIM_ACTION_HOLD_MIN = 0.05
SIM_TRACK_RMSE_MIN = 0.10


def median_sample_dt(df: pd.DataFrame) -> float:
    """Median positive timestamp step, in seconds."""
    if "timestamp" not in df.columns:
        raise KeyError("timestamp column required")
    t = np.asarray(df["timestamp"], dtype=float)
    if t.size < 2:
        raise ValueError("need at least two timestamps")
    dt = np.diff(t)
    dt = dt[np.isfinite(dt) & (dt > 0)]
    if dt.size == 0:
        raise ValueError("need a positive timestamp step")
    return float(np.median(dt))


def command_profile(df: pd.DataFrame) -> dict[str, float | str]:
    """Per-hand finger activity and arm command style.

    ``action_hold`` is the larger fraction of steps whose 7 arm targets
    repeat the previous step. ``track_rmse`` is the larger arm state-action
    RMSE. ``grasp_hand`` is the hand whose finger joints vary more.
    """
    norm = normalize_episode_df(df)
    hold: dict[str, float] = {}
    track: dict[str, float] = {}
    finger_std: dict[str, float] = {}
    for side, letter in (("left", "l"), ("right", "r")):
        q = norm[joint_cols("state", letter)].to_numpy(dtype=float)
        qa = norm[joint_cols("action", letter)].to_numpy(dtype=float)
        hand = norm[hand_cols("state", letter)].to_numpy(dtype=float)
        step = np.linalg.norm(np.diff(qa, axis=0), axis=1)
        hold[side] = float(np.mean(step < ACTION_HOLD_EPS)) if step.size else 0.0
        track[side] = float(np.sqrt(np.mean((q - qa) ** 2)))
        finger_std[side] = float(np.mean(np.std(hand, axis=0)))
    grasp = "left" if finger_std["left"] >= finger_std["right"] else "right"
    return {
        "action_hold": max(hold.values()),
        "track_rmse": max(track.values()),
        "left_finger_std": finger_std["left"],
        "right_finger_std": finger_std["right"],
        "left_action_hold": hold["left"],
        "right_action_hold": hold["right"],
        "left_track_rmse": track["left"],
        "right_track_rmse": track["right"],
        "grasp_hand": grasp,
    }


def detect_domain(df: pd.DataFrame) -> Literal["real", "sim"]:
    """Real vs sim from command style: held waypoints and loose tracking.

    Sim requires both signs. A single repeated target frame does not flip a
    real log, and a brief tracking spike does not flip one either.
    """
    profile = command_profile(df)
    held = float(profile["action_hold"]) >= SIM_ACTION_HOLD_MIN
    loose = float(profile["track_rmse"]) >= SIM_TRACK_RMSE_MIN
    return "sim" if held and loose else "real"


def detect_grasp_hand(df: pd.DataFrame) -> Literal["left", "right"]:
    """Hand that opens and closes. The other hand's fingers stay nearly still."""
    hand = command_profile(df)["grasp_hand"]
    return "left" if hand == "left" else "right"


def estimate_fps(df: pd.DataFrame, dataset: DatasetId | str | None = None) -> float:
    t = episode_timestamps(
        df, NOMINAL_FPS[_canon_dataset(dataset)] if dataset is not None else None
    )
    if len(t) < 2:
        if dataset is None:
            return 30.0
        return NOMINAL_FPS[_canon_dataset(dataset)]
    dt = float(np.median(np.diff(t)))
    return 1.0 / dt if dt > 1e-9 else NOMINAL_FPS.get(_canon_dataset(dataset) if dataset else "1st", 30.0)
