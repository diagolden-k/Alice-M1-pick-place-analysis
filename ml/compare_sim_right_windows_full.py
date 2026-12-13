#!/usr/bin/env python3
"""In-sample fail-tail scan on all 43 sim episodes.

Ranks and the fail-side of each feature both come from the full sample.
This describes separation. It is not a held-out accuracy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "ml" / "outputs" / "sim_right" / "combined_feature_bank.csv"
OUT = ROOT / "ml" / "outputs" / "sim_right" / "fall_protocol"
FAIL_PCT = 0.75

FEATURES = [
    "novel_fall_omega_max",
    "novel_fall_speed_max",
    "novel_fall_vz_min",
    "novel_fall_tip_delta",
    "novel_fall_pitch_delta",
    "novel_fall_roll_delta",
    "novel_pre_omega_max",
    "novel_pre_speed_max",
    "novel_pre_vz_min",
    "novel_pre_tip_delta",
    "novel_pre_pitch_delta",
    "novel_pre_roll_delta",
    "cube_upright_angle_release",
    "cube_tip_release",
    "cube_pitch_release",
    "cube_roll_release",
    "novel_omega_place_maxabs",
    "novel_omega_carry_maxabs",
    "approach_speed_maxabs",
]

SETS = {
    "fall_motion": ["novel_fall_omega_max", "novel_fall_speed_max", "novel_fall_vz_min"],
    "fall_speed_vz": ["novel_fall_speed_max", "novel_fall_vz_min"],
    "pre_motion": ["novel_pre_omega_max", "novel_pre_speed_max", "novel_pre_vz_min"],
    "fall_angle": ["novel_fall_tip_delta", "novel_fall_pitch_delta", "novel_fall_roll_delta"],
    "pre_angle": ["novel_pre_tip_delta", "novel_pre_pitch_delta", "novel_pre_roll_delta"],
    "release_pose": [
        "cube_upright_angle_release",
        "cube_tip_release",
        "cube_pitch_release",
        "cube_roll_release",
    ],
    "place_and_carry_omega": ["novel_omega_place_maxabs", "novel_omega_carry_maxabs"],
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


def violent_rank(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    d = cohens_d(x, y)
    rank = ecdf(x, x)
    # d < 0: successes are smaller, high values are the fail tail.
    return (rank if d <= 0 else 1.0 - rank), d


def summarize(name: str, kind: str, call: np.ndarray, y: np.ndarray, extra: dict) -> dict:
    decided = call == 0
    n = int(decided.sum())
    n_fail = int((y[decided] == 0).sum()) if n else 0
    n_success = int((y[decided] == 1).sum()) if n else 0
    return {
        "name": name,
        "kind": kind,
        "n_called_fail": n,
        "true_fail": n_fail,
        "true_success": n_success,
        "accuracy": (n_fail / n) if n else float("nan"),
        "coverage": n / len(y),
        **extra,
    }


def main() -> None:
    df = pd.read_csv(BANK)
    y = df["label"].to_numpy(int)
    base_fail = float(np.mean(y == 0))
    rows = []
    ranks = {}
    for name in FEATURES:
        if name not in df.columns:
            print("missing", name)
            continue
        rank, d = violent_rank(df[name].to_numpy(float), y)
        ranks[name] = rank
        call = np.where(rank >= FAIL_PCT, 0, -1)
        # raw tails, before choosing a side
        x = df[name].to_numpy(float)
        lo, hi = np.nanquantile(x, [0.25, 0.75])
        rows.append(
            summarize(
                name,
                "feature",
                call,
                y,
                {
                    "d_success_minus_fail": d,
                    "low25_success_rate": float(y[x <= lo].mean()),
                    "high25_success_rate": float(y[x >= hi].mean()),
                    "low25_n": int((x <= lo).sum()),
                    "high25_n": int((x >= hi).sum()),
                },
            )
        )
    for name, cols in SETS.items():
        worst = np.max(np.column_stack([ranks[c] for c in cols]), axis=1)
        call = np.where(worst >= FAIL_PCT, 0, -1)
        rows.append(summarize(name, "combo", call, y, {"features": " ".join(cols)}))

    out = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "full_sample_tails.csv"
    out.to_csv(path, index=False)
    print(f"base fail rate {base_fail:.3f}  n={len(y)}")
    print("--- features: called tail is the side with fewer successes ---")
    feat = out[out.kind == "feature"].sort_values("accuracy", ascending=False)
    for _, r in feat.iterrows():
        print(
            f"{r['name']:32} d {r['d_success_minus_fail']:+5.2f}  "
            f"low25 succ {r['low25_success_rate']:.2f} (n={r['low25_n']:.0f})  "
            f"high25 succ {r['high25_success_rate']:.2f} (n={r['high25_n']:.0f})  "
            f"call {r['n_called_fail']:.0f}  acc {r['accuracy']:.3f}  "
            f"fail/success {r['true_fail']:.0f}/{r['true_success']:.0f}"
        )
    print("--- combinations (OR of fail tails) ---")
    for _, r in out[out.kind == "combo"].iterrows():
        print(
            f"{r['name']:24} call {r['n_called_fail']:.0f}/{len(y)}  "
            f"acc {r['accuracy']:.3f}  fail/success {r['true_fail']:.0f}/{r['true_success']:.0f}"
        )
    print("wrote", path)


if __name__ == "__main__":
    main()
