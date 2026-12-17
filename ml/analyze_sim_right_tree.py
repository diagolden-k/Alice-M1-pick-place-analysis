#!/usr/bin/env python3
"""Shallow decision trees on the 2nd fall/pre/angle features.

Fit on the frozen explore split, score confirm once. A full-sample tree is
printed only to show the splits the labels would pick.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parents[1]
BANK = ROOT / "ml" / "outputs" / "sim_right" / "combined_feature_bank.csv"
SPLIT = ROOT / "ml" / "outputs" / "sim_right" / "baseline" / "explore_confirm_split.csv"
OUT = ROOT / "ml" / "outputs" / "sim_right" / "fall_protocol"

SETS = {
    "fall_motion": ["novel_fall_omega_max", "novel_fall_speed_max", "novel_fall_vz_min"],
    "pre_motion": ["novel_pre_omega_max", "novel_pre_speed_max", "novel_pre_vz_min"],
    "fall_speed_vz": ["novel_fall_speed_max", "novel_fall_vz_min"],
    "release_pose": [
        "cube_upright_angle_release",
        "cube_pitch_release",
        "cube_roll_release",
    ],
    "angles": [
        "novel_fall_tip_delta",
        "novel_fall_pitch_delta",
        "novel_fall_roll_delta",
        "cube_upright_angle_release",
    ],
    "fall_and_pre": [
        "novel_fall_omega_max",
        "novel_fall_speed_max",
        "novel_fall_vz_min",
        "novel_pre_omega_max",
        "novel_pre_speed_max",
        "novel_pre_vz_min",
    ],
}


def fit_tree(X, y, depth):
    clf = DecisionTreeClassifier(
        max_depth=depth,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X, y)
    return clf


def main() -> None:
    df = pd.read_csv(BANK).merge(pd.read_csv(SPLIT)[["episode", "split"]], on="episode")
    y = df["label"].to_numpy(int)
    explore = df["split"].eq("explore").to_numpy()
    confirm = ~explore
    majority = float(max(y.mean(), 1 - y.mean()))
    rows = []
    texts = []
    for name, cols in SETS.items():
        X = df[cols].to_numpy(float)
        for depth in (1, 2, 3):
            clf = fit_tree(X[explore], y[explore], depth)
            pred = clf.predict(X[confirm])
            acc = float(accuracy_score(y[confirm], pred))
            f1 = float(f1_score(y[confirm], pred, zero_division=0))
            rows.append(
                {
                    "set": name,
                    "depth": depth,
                    "n_leaves": int(clf.get_n_leaves()),
                    "confirm_acc": acc,
                    "confirm_f1": f1,
                    "confirm_n": int(confirm.sum()),
                }
            )
            if depth == 2 and name in ("fall_motion", "fall_speed_vz", "fall_and_pre"):
                texts.append(
                    f"## {name} depth 2, fit on explore\n\n```\n"
                    + export_text(clf, feature_names=cols, decimals=4)
                    + "```\n"
                )
        full = fit_tree(X, y, 2)
        texts.append(
            f"## {name} depth 2, fit on all 43 (descriptive)\n\n```\n"
            + export_text(full, feature_names=cols, decimals=4)
            + "```\n"
            + f"in-sample acc {full.score(X, y):.3f}\n"
        )
    table = pd.DataFrame(rows).sort_values(["confirm_acc", "confirm_f1"], ascending=False)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "decision_tree_confirm.csv", index=False)
    report = [
        "# Decision tree on 2nd windows",
        "",
        f"Explore/confirm is the existing 65/35 split. Majority on all 43 is {majority:.3f}.",
        "Tree: max_depth 1–3, min_samples_leaf 5, class_weight balanced.",
        "Every confirm episode is labeled. There is no abstain.",
        "",
        "| set | depth | leaves | confirm acc | confirm F1 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for _, r in table.iterrows():
        report.append(
            f"| {r['set']} | {int(r['depth'])} | {int(r['n_leaves'])} | {r['confirm_acc']:.3f} | {r['confirm_f1']:.3f} |"
        )
    report.append("")
    report.extend(texts)
    (OUT / "DECISION_TREE_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(table.to_string(index=False))
    print("majority", round(majority, 3))
    print("wrote", OUT / "decision_tree_confirm.csv")


if __name__ == "__main__":
    main()
