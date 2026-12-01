#!/usr/bin/env python3
"""Score locked/strict/plus3 features on the other project's Dev/Test split.

Expects:
  - their_splits/{development,test,fold_*}.csv
  - ../../augmentation_levels/augmented_feature_cache.csv OR --cache
  - novel features CSV OR --novel
Prints OOF (their 5 folds) and one-shot Test metrics.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
SETS = {
    "locked5": [
        "approach_track_err_std",
        "approach_speed_maxabs",
        "lift_closure_std",
        "carry_right_vy_mean",
        "prop_retreat_burst_speed",
    ],
    "strict5": [
        "carry_right_vy_mean",
        "approach_track_err_std",
        "novel_post_release_omega_max",
        "novel_finger_sync_at_grasplift_mean",
        "novel_lift_closure_slope",
    ],
    "plus3": [
        "approach_track_err_std",
        "approach_speed_maxabs",
        "lift_closure_std",
        "carry_right_vy_mean",
        "prop_retreat_burst_speed",
        "novel_finger_sync_at_grasplift_mean",
        "novel_lift_closure_slope",
        "novel_post_release_omega_max",
    ],
}


def ep_from_other(s: str) -> int:
    return int(s.split("episode_")[1].split(".")[0])


def load_split(path: Path):
    with path.open() as f:
        return [(ep_from_other(r["episode_id"]), int(r["label"])) for r in csv.DictReader(f)]


def make(C: float = 1.0):
    return Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C, max_iter=4000, class_weight="balanced", random_state=42
                ),
            ),
        ]
    )


def tune(X, y):
    n_splits = max(2, min(4, int(np.bincount(y).min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    best_C, best = 1.0, -1.0
    for C in (0.1, 0.3, 1.0, 3.0, 10.0):
        accs = []
        for tr, te in cv.split(X, y):
            accs.append(accuracy_score(y[te], make(C).fit(X[tr], y[tr]).predict(X[te])))
        m = float(np.mean(accs))
        if m > best:
            best, best_C = m, C
    return best_C


def metrics(y, p):
    return {
        "acc": float(accuracy_score(y, p)),
        "bal": float(balanced_accuracy_score(y, p)),
        "f1": float(f1_score(y, p, zero_division=0)),
        "fail_recall": float(recall_score(y, p, pos_label=0, zero_division=0)),
        "n": int(len(y)),
        "correct": int((y == p).sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--novel", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=HERE / "their_splits")
    args = ap.parse_args()

    cache = {}
    with args.cache.open() as f:
        for r in csv.DictReader(f):
            if r.get("is_synthetic", "0") not in ("0", "False", "false"):
                continue
            cache[int(float(r["episode"]))] = r
    novel = {}
    with args.novel.open() as f:
        for r in csv.DictReader(f):
            novel[int(float(r["episode"]))] = r

    dev = load_split(args.splits / "development.csv")
    test = load_split(args.splits / "test.csv")
    folds = [
        (
            load_split(args.splits / f"fold_{i}" / "train.csv"),
            load_split(args.splits / f"fold_{i}" / "valid.csv"),
        )
        for i in range(1, 6)
    ]

    def get_X(eps, feats):
        X, y = [], []
        for ep, lab in eps:
            row, nr = cache[ep], novel[ep]
            vec = []
            for feat in feats:
                src = nr if feat.startswith("novel_") else row
                v = src[feat]
                vec.append(float(v) if v not in ("", "nan", "None") else np.nan)
            X.append(vec)
            y.append(lab)
        return np.asarray(X, float), np.asarray(y, int)

    out = {}
    for name, feats in SETS.items():
        oof = np.zeros(len(dev), int)
        ep_to_i = {ep: i for i, (ep, _) in enumerate(dev)}
        for tr, va in folds:
            Xtr, ytr = get_X(tr, feats)
            Xva, _ = get_X(va, feats)
            C = tune(Xtr, ytr)
            pred = make(C).fit(Xtr, ytr).predict(Xva)
            for (ep, _), pr in zip(va, pred):
                oof[ep_to_i[ep]] = pr
        ydev = np.array([lab for _, lab in dev])
        Xd, yd = get_X(dev, feats)
        Xt, yt = get_X(test, feats)
        C = tune(Xd, yd)
        pred_te = make(C).fit(Xd, yd).predict(Xt)
        out[name] = {
            "features": feats,
            "oof": metrics(ydev, oof),
            "test": metrics(yt, pred_te),
            "C_test": C,
        }
        print(name, out[name]["oof"], out[name]["test"])

    (HERE / "our_features_on_their_split.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
