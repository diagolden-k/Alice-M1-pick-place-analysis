#!/usr/bin/env python3
"""2nd-only fall-window protocol.

Real and sim do not share a feature list. Sim failure is rotation/tilt after
release, including the drop, so the score uses only the 0.5 s after the hand
opens. Cuts are quartiles of the explore distribution (no label fitting).
The middle band abstains. Confirm is scored once on the frozen explore split.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "ml" / "outputs" / "sim_right" / "combined_feature_bank.csv"
SPLIT = ROOT / "ml" / "outputs" / "sim_right" / "baseline" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "sim_right" / "fall_protocol"
OUT.mkdir(parents=True, exist_ok=True)

# High value = more violent release = failure. vz is flipped later.
VIOLENT_HIGH = ("novel_fall_omega_max", "novel_fall_speed_max")
VIOLENT_LOW = ("novel_fall_vz_min",)
FAIL_PCT = 0.75


def ecdf(train: np.ndarray, values: np.ndarray) -> np.ndarray:
    ref = np.sort(train[np.isfinite(train)])
    if len(ref) == 0:
        return np.full(len(values), 0.5)
    return np.searchsorted(ref, values, side="right") / len(ref)


def violent_parts(df: pd.DataFrame, explore: np.ndarray) -> dict[str, np.ndarray]:
    parts = {}
    for name in VIOLENT_HIGH:
        parts[name] = ecdf(df.loc[explore, name].to_numpy(float), df[name].to_numpy(float))
    for name in VIOLENT_LOW:
        # Low vz (faster drop) is violent, so invert the rank.
        parts[name] = 1.0 - ecdf(df.loc[explore, name].to_numpy(float), df[name].to_numpy(float))
    return parts


def decide(parts: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return (call, score). call is 0 fail or -1 abstain. Score is 0-100, high=calm."""
    omega = parts["novel_fall_omega_max"]
    speed = parts["novel_fall_speed_max"]
    vz = parts["novel_fall_vz_min"]
    violence = (omega + speed + vz) / 3.0
    score = (1.0 - violence) * 100.0
    call = np.full(len(violence), -1, dtype=int)
    # Only the violent tail is a reliable fail. The calm tail is not a reliable
    # success (success rate stays near 0.67 even in the bottom quartile).
    fail = (omega >= FAIL_PCT) | (speed >= FAIL_PCT) | (vz >= FAIL_PCT)
    call[fail] = 0
    return call, score


def pack(y: np.ndarray, call: np.ndarray) -> dict:
    decided = call >= 0
    n = int(decided.sum())
    acc = float(np.mean(call[decided] == y[decided])) if n else float("nan")
    return {
        "n": int(len(y)),
        "n_decided": n,
        "coverage": float(decided.mean()) if len(y) else 0.0,
        "accuracy_on_decided": acc,
        "n_success_call": int((call == 1).sum()),
        "n_fail_call": int((call == 0).sum()),
        "n_abstain": int((call < 0).sum()),
    }


def main() -> None:
    if not BANK.exists():
        raise FileNotFoundError(BANK)
    df = pd.read_csv(BANK).merge(pd.read_csv(SPLIT)[["episode", "split"]], on="episode")
    need = list(VIOLENT_HIGH + VIOLENT_LOW)
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise SystemExit(f"missing {missing}; run: python ml/build_sim_right_feature_bank.py --novel-only")

    y = df["label"].to_numpy(int)
    explore = df["split"].eq("explore").to_numpy()
    confirm = ~explore
    parts = violent_parts(df, explore)
    call, score = decide(parts)

    rows = df[["episode", "label", "split"]].copy()
    rows["fall_score_0_100"] = score
    rows["call"] = call
    rows["call_name"] = rows["call"].map({1: "success", 0: "fail", -1: "abstain"})
    for name, values in parts.items():
        rows[f"pct_{name}"] = values
    rows.to_csv(OUT / "episode_calls.csv", index=False)

    summary = {
        "features": need,
        "rule": {
            "fail_if_any_violent_pct_ge": FAIL_PCT,
            "else": "abstain",
            "success_call": "not emitted; calm hand motion is not a reliable success",
            "thresholds": "explore empirical distribution only; labels not used to set cuts",
        },
        "explore": pack(y[explore], call[explore]),
        "confirm": pack(y[confirm], call[confirm]),
        "all": pack(y, call),
        "majority_all": float(max(y.mean(), 1 - y.mean())),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def line(tag: str, block: dict) -> str:
        acc = block["accuracy_on_decided"]
        acc_s = "n/a" if acc != acc else f"{acc:.3f}"
        return (
            f"- {tag}: decided {block['n_decided']}/{block['n']} "
            f"(coverage {block['coverage']:.2f}), accuracy {acc_s}, "
            f"abstain {block['n_abstain']}"
        )

    c = summary["confirm"]
    report = f"""# Sim fall-window protocol (2nd only)

Failure for this dataset is rotation or tilt after release, including the drop.
The score uses three hand signals from the 0.5 s after the fingers open:

- `novel_fall_omega_max`
- `novel_fall_speed_max`
- `novel_fall_vz_min` (more downward = more violent)

Ranks are computed against the **explore** distribution. Labels do not set the cuts.

- **Fail** if any violent rank ≥ {FAIL_PCT}
- **Abstain** otherwise. The score is still written so episodes can be ranked.
  A calm hand is not called success: that tail is only weakly enriched for success.

1st features (approach tracking, retreat, absolute finger closure) are not in this rule.

## Result

{line("explore", summary["explore"])}
{line("confirm", summary["confirm"])}
{line("all", summary["all"])}

Majority class on all 43 episodes: {summary["majority_all"]:.3f}.
Confirm accuracy is only over episodes the rule is willing to call.
Cube top-5 on this same confirm split was 0.625 with no abstentions.

## Artifacts

- `episode_calls.csv`
- `summary.json`
"""
    (OUT / "FALL_PROTOCOL_REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
