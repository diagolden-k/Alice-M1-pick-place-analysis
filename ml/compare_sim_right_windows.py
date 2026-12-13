#!/usr/bin/env python3
"""Same fail-if-extreme rule on alternate 2nd windows.

Direction of each feature (which tail is 'violent') is the sign of Cohen's d
on explore only. The cut stays at the explore 75th percentile. Confirm is not
used to choose features or cuts.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "ml" / "outputs" / "sim_right" / "combined_feature_bank.csv"
SPLIT = ROOT / "ml" / "outputs" / "sim_right" / "baseline" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "sim_right" / "fall_protocol"
FAIL_PCT = 0.75

SETS: dict[str, list[str]] = {
    "fall_motion": ["novel_fall_omega_max", "novel_fall_speed_max", "novel_fall_vz_min"],
    "pre_motion": ["novel_pre_omega_max", "novel_pre_speed_max", "novel_pre_vz_min"],
    "fall_angle": ["novel_fall_tip_delta", "novel_fall_pitch_delta", "novel_fall_roll_delta"],
    "pre_angle": ["novel_pre_tip_delta", "novel_pre_pitch_delta", "novel_pre_roll_delta"],
    "release_pose": [
        "cube_upright_angle_release",
        "cube_tip_release",
        "cube_pitch_release",
        "cube_roll_release",
    ],
    "fall_omega_only": ["novel_fall_omega_max"],
    "fall_speed_only": ["novel_fall_speed_max"],
    "fall_vz_only": ["novel_fall_vz_min"],
    "pre_omega_only": ["novel_pre_omega_max"],
    "pre_speed_only": ["novel_pre_speed_max"],
    "place_omega_only": ["novel_omega_place_maxabs"],
    "carry_omega_only": ["novel_omega_carry_maxabs"],
}


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    x1, x0 = x[y == 1], x[y == 0]
    x1, x0 = x1[np.isfinite(x1)], x0[np.isfinite(x0)]
    if len(x1) < 2 or len(x0) < 2:
        return 0.0
    sp = np.sqrt(((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1)) / (len(x1) + len(x0) - 2))
    return 0.0 if sp < 1e-12 else float((x1.mean() - x0.mean()) / sp)


def ecdf(train: np.ndarray, values: np.ndarray) -> np.ndarray:
    ref = np.sort(train[np.isfinite(train)])
    return np.searchsorted(ref, values, side="right") / max(len(ref), 1)


def evaluate(df: pd.DataFrame, y: np.ndarray, explore: np.ndarray, names: list[str]) -> dict:
    violent = []
    signs = {}
    for name in names:
        x = df[name].to_numpy(float)
        d = cohens_d(x[explore], y[explore])
        signs[name] = float(np.sign(d)) if d != 0 else 1.0
        rank = ecdf(x[explore], x)
        # d < 0 means successes are smaller, so the high tail is fail-like.
        violent.append(rank if d <= 0 else 1.0 - rank)
    worst = np.max(np.column_stack(violent), axis=1)
    call = np.where(worst >= FAIL_PCT, 0, -1)
    out = {"signs": signs}
    for tag, mask in ("explore", explore), ("confirm", ~explore):
        decided = (call >= 0) & mask
        n = int(decided.sum())
        acc = float(np.mean(call[decided] == y[decided])) if n else float("nan")
        out[tag] = {
            "n_decided": n,
            "n": int(mask.sum()),
            "accuracy": acc,
            "n_wrong": int(np.sum(decided & (call != y))),
        }
    return out


def main() -> None:
    df = pd.read_csv(BANK).merge(pd.read_csv(SPLIT)[["episode", "split"]], on="episode")
    y = df["label"].to_numpy(int)
    explore = df["split"].eq("explore").to_numpy()
    rows = []
    for name, cols in SETS.items():
        missing = [c for c in cols if c not in df.columns]
        if missing:
            print(f"skip {name}: missing {missing}")
            continue
        result = evaluate(df, y, explore, cols)
        c = result["confirm"]
        e = result["explore"]
        rows.append(
            {
                "set": name,
                "features": " ".join(cols),
                "explore_decided": e["n_decided"],
                "explore_acc": e["accuracy"],
                "confirm_decided": c["n_decided"],
                "confirm_n": c["n"],
                "confirm_acc": c["accuracy"],
                "confirm_wrong": c["n_wrong"],
            }
        )
        print(
            f"{name:20} confirm {c['n_decided']:2d}/{c['n']}  acc {c['accuracy']:.3f}  "
            f"wrong {c['n_wrong']}   explore {e['n_decided']:2d}/{e['n']} acc {e['accuracy']:.3f}"
        )
    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT / "window_comparison.csv", index=False)
    print(f"wrote {OUT / 'window_comparison.csv'}")


if __name__ == "__main__":
    main()
