#!/usr/bin/env python3
"""Leakage-free 5-fold for Strict selection.

Each fold:
  - test episodes are invisible to every gate (effect, permutation, FDR, bootstrap)
  - Strict shortlist is rebuilt on the other four folds only
  - C is tuned on those four folds, then the held-out fold is scored once

A frozen-Strict5 row uses the same folds but the historical five features,
so it is a reference, not a leakage-free selection score.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test8_heldout_reselection as held  # noqa: E402

OUT = HERE.parent / "results" / "04_leakage_free_5fold"
OUT.mkdir(parents=True, exist_ok=True)

N_SPLITS = 5
N_PERM = 1000
N_BOOT = 60
SEED = 42


def majority_acc(y_true: np.ndarray) -> float:
    if len(y_true) == 0:
        return float("nan")
    maj = int(np.bincount(y_true).argmax())
    return float(np.mean(y_true == maj))


def score_pred(y_true, pred) -> dict:
    return {
        "acc": float(accuracy_score(y_true, pred)),
        "bal": float(balanced_accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "fail_recall": float(recall_score(y_true, pred, pos_label=0, zero_division=0)),
        "majority": majority_acc(y_true),
        "n_test": int(len(y_true)),
        "n_fail": int(np.sum(y_true == 0)),
        "n_succ": int(np.sum(y_true == 1)),
    }


def main():
    df, X, y, ids, names, phys_ok, mech, locked = held.load_pool()
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    fold_rows = []
    pred_rows = []
    print(f"N={len(y)} success={int((y==1).sum())} fail={int((y==0).sum())} pool={len(names)}")

    for fold, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y), start=1):
        print(f"Fold {fold}/{N_SPLITS}  train={len(tr)} test={len(te)} ...", flush=True)
        rng = np.random.default_rng(SEED + fold)
        selected = held.select_strict_on_rows(
            X[tr],
            y[tr],
            names,
            phys_ok,
            mech,
            locked,
            n_perm=N_PERM,
            n_boot=N_BOOT,
            rng=rng,
            boot_seed=SEED + 100 + fold,
        )
        feats = selected["shortlist"]
        gate = selected["gate"]
        n_strict = int(gate["pass_strict"].sum())
        n_strong = int(gate["pass_strong"].sum())
        print(f"  tier={selected['tier']} n_strict={n_strict} shortlist={feats}", flush=True)

        metrics = None
        pred = None
        C = None
        if feats:
            metrics = held.eval_features(X, y, feats, tr, te, names)
            if metrics:
                cols = [names.index(f) for f in feats]
                C = metrics["C"]
                pred = held.make_logreg(C).fit(X[tr][:, cols], y[tr]).predict(X[te][:, cols])

        frozen = held.eval_features(X, y, held.STRICT5, tr, te, names)
        frozen_pred = None
        if frozen:
            cols_f = [names.index(f) for f in held.STRICT5]
            frozen_pred = (
                held.make_logreg(frozen["C"]).fit(X[tr][:, cols_f], y[tr]).predict(X[te][:, cols_f])
            )

        yte = y[te]
        row = {
            "fold": fold,
            "n_train": int(len(tr)),
            "n_test": int(len(te)),
            "n_fail_test": int(np.sum(yte == 0)),
            "n_succ_test": int(np.sum(yte == 1)),
            "test_episodes": ",".join(str(int(i)) for i in ids[te]),
            "tier": selected["tier"],
            "n_pass_strict": n_strict,
            "n_pass_strong": n_strong,
            "n_features": len(feats),
            "features": ",".join(feats),
            "orig_strict5_in_shortlist": int(sum(f in feats for f in held.STRICT5)),
            "C": None if metrics is None else metrics["C"],
            "acc": None if metrics is None else metrics["acc"],
            "bal": None if metrics is None else metrics["bal"],
            "fail_recall": None if metrics is None else metrics["fail_recall"],
            "majority": majority_acc(yte),
            "frozen_strict5_acc": None if frozen is None else frozen["acc"],
            "frozen_strict5_bal": None if frozen is None else frozen["bal"],
            "frozen_strict5_fail_recall": None if frozen is None else frozen["fail_recall"],
            "frozen_C": None if frozen is None else frozen["C"],
        }
        fold_rows.append(row)
        if metrics:
            print(
                f"  leakage-free acc={metrics['acc']:.3f}  "
                f"frozen Strict5 acc={frozen['acc']:.3f}  majority={row['majority']:.3f}",
                flush=True,
            )

        for i, epi in enumerate(ids[te]):
            pred_rows.append(
                {
                    "fold": fold,
                    "episode": int(epi),
                    "label": int(yte[i]),
                    "pred_leakage_free": None if pred is None else int(pred[i]),
                    "correct_leakage_free": None if pred is None else int(pred[i] == yte[i]),
                    "pred_frozen_strict5": None if frozen_pred is None else int(frozen_pred[i]),
                    "correct_frozen_strict5": None
                    if frozen_pred is None
                    else int(frozen_pred[i] == yte[i]),
                    "features": ",".join(feats),
                }
            )

    folds = pd.DataFrame(fold_rows)
    preds = pd.DataFrame(pred_rows)
    folds.to_csv(OUT / "fold_scores.csv", index=False)
    preds.to_csv(OUT / "oof_predictions.csv", index=False)

    lf = preds["correct_leakage_free"].dropna().astype(int)
    fr = preds["correct_frozen_strict5"].dropna().astype(int)
    y_all = preds["label"].to_numpy(int)
    pooled_lf = score_pred(y_all, preds["pred_leakage_free"].to_numpy(int)) if lf.notna().all() else None
    # recompute pooled from arrays if any None
    ok = preds["pred_leakage_free"].notna()
    pooled = {
        "leakage_free": score_pred(
            preds.loc[ok, "label"].to_numpy(int),
            preds.loc[ok, "pred_leakage_free"].to_numpy(int),
        ),
        "frozen_strict5": score_pred(
            preds["label"].to_numpy(int),
            preds["pred_frozen_strict5"].to_numpy(int),
        ),
    }
    summary = {
        "protocol": (
            "StratifiedKFold k=5, shuffle, seed=42. "
            "Each test fold is excluded from G1-G6. "
            "Shortlist rebuilt on train only, then scored once."
        ),
        "n_episodes": int(len(y)),
        "n_splits": N_SPLITS,
        "n_perm": N_PERM,
        "n_boot": N_BOOT,
        "seed": SEED,
        "fold_acc_mean": float(folds["acc"].mean()),
        "fold_acc_std": float(folds["acc"].std(ddof=1)),
        "fold_bal_mean": float(folds["bal"].mean()),
        "fold_fail_recall_mean": float(folds["fail_recall"].mean()),
        "frozen_fold_acc_mean": float(folds["frozen_strict5_acc"].mean()),
        "frozen_fold_acc_std": float(folds["frozen_strict5_acc"].std(ddof=1)),
        "pooled": pooled,
        "folds": fold_rows,
        "notes": [
            "Test-fold episodes never enter effect size, permutation, FDR, or bootstrap.",
            "C is chosen by inner stratified CV on the training fold only.",
            "Physics allowlist is label-blind name rules, shared across folds.",
            "The novel/existing pool was still designed on this 48-episode batch (historical soft leakage).",
            "frozen_strict5 uses the historical five names, so it is not a leakage-free selection score.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# 누수 제외 5-fold",
        "",
        "각 fold의 테스트 에피소드는 효과크기, 순열검정, FDR, 안정성 bootstrap에 들어가지 않습니다.",
        "피처는 나머지 4개 fold에서만 Strict 게이트로 다시 고르고, C도 그 학습 fold 안에서만 고른 뒤 테스트 fold를 한 번 채점합니다.",
        "",
        f"- 분할: StratifiedKFold k=5, shuffle, seed={SEED}",
        f"- 순열 {N_PERM}회, 안정성 bootstrap {N_BOOT}회 (학습 fold 안에서만)",
        f"- 모델: LogReg L2, class_weight=balanced, StandardScaler",
        "",
        "## 결과",
        "",
        f"- 누수 제외 fold Acc 평균: **{summary['fold_acc_mean']:.3f}** ± {summary['fold_acc_std']:.3f}",
        f"- 누수 제외 pooled Acc (48명을 한 번씩): **{pooled['leakage_free']['acc']:.3f}**",
        f"- 같은 예측의 balanced Acc {pooled['leakage_free']['bal']:.3f}, 실패 recall {pooled['leakage_free']['fail_recall']:.3f}",
        f"- 참고: 같은 fold에 역사적 Strict5를 고정하면 fold Acc 평균 {summary['frozen_fold_acc_mean']:.3f}, pooled {pooled['frozen_strict5']['acc']:.3f}",
        "  (이 목록은 48개 전체를 보고 고른 것이라 누수 제외 점수가 아닙니다.)",
        "",
        "| fold | test n | tier | 고른 피처 수 | 원래 5개 중 | Acc | bal | fail recall | 고정 Strict5 Acc |",
        "| ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in fold_rows:
        lines.append(
            f"| {r['fold']} | {r['n_test']} | {r['tier']} | {r['n_features']} | "
            f"{r['orig_strict5_in_shortlist']}/5 | {r['acc']:.3f} | {r['bal']:.3f} | "
            f"{r['fail_recall']:.3f} | {r['frozen_strict5_acc']:.3f} |"
        )
    lines += ["", "### fold별 숏리스트", ""]
    for r in fold_rows:
        lines.append(f"- fold {r['fold']} ({r['tier']}): `{r['features']}`")
        lines.append(f"  - test episodes: {r['test_episodes']}")
    lines += [
        "",
        "## 읽는 법",
        "",
        "테스트 fold의 라벨은 피처를 고르는 데 쓰이지 않았습니다.",
        "그래도 피처 후보 389개 자체는 이 48개 배치를 보고 만든 은행이라, 이름 수준의 soft leakage는 남아 있습니다.",
        "고정 Strict5 열은 같은 분할에서 ‘이미 고른 5개’의 점수입니다.",
        "",
    ]
    (OUT / "LEAKAGE_FREE_5FOLD_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(
        f"leakage-free fold mean {summary['fold_acc_mean']:.3f}  "
        f"pooled {pooled['leakage_free']['acc']:.3f}"
    )
    print("wrote", OUT)


if __name__ == "__main__":
    main()
