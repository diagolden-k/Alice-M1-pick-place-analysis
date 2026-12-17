#!/usr/bin/env python3
"""Figures for the real vs sim contrast report."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "ml" / "outputs" / "domain_contrast" / "figures"
DATA = ROOT / "ml" / "outputs" / "domain_contrast"

font_manager.fontManager.addfont(r"C:\Windows\Fonts\malgun.ttf")
plt.rcParams.update(
    {
        "font.family": "Malgun Gothic",
        "axes.unicode_minus": False,
        "mathtext.default": "regular",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.6,
        "axes.axisbelow": True,
    }
)

REAL = "#4C78A8"
SIM = "#E45756"
IDLE = "#B0B0B0"
OK = "#54A24B"


def _is_numeric_label(text: str) -> bool:
    token = text.replace("\u2212", "-").replace(" ", "")
    if token == "":
        return True
    try:
        float(token)
    except ValueError:
        return False
    return True


def _ascii_ticks(ax: plt.Axes) -> None:
    def fmt(value: float, _pos: int) -> str:
        return f"{value:g}".replace("\u2212", "-")

    for axis in (ax.xaxis, ax.yaxis):
        texts = [tick.get_text() for tick in axis.get_ticklabels()]
        if texts and all(_is_numeric_label(text) for text in texts):
            axis.set_major_formatter(plt.FuncFormatter(fmt))


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    for ax in fig.axes:
        _ascii_ticks(ax)
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight")
    plt.close(fig)


def fig_collection() -> None:
    probe = pd.read_csv(DATA.parent / "sim_right" / "hand_domain_probe.csv")
    # duration is not in the probe; use known episode tables via n frames * not stored.
    phase_r = pd.read_csv(ROOT / "viz" / "outputs" / "episode_phase_features.csv")
    phase_s = pd.read_csv(ROOT / "ml" / "outputs" / "sim_right" / "episode_phase_features.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.6))

    rates = [phase_r.label.mean() * 100, phase_s.label.mean() * 100]
    axes[0].bar(["Real\n48개", "Sim\n43개"], rates, color=[REAL, SIM], width=0.62)
    axes[0].set_ylabel("성공 비율 (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("라벨 비율")
    for i, (n_s, n) in enumerate([(int(phase_r.label.sum()), len(phase_r)), (int(phase_s.label.sum()), len(phase_s))]):
        axes[0].text(i, rates[i] + 3, f"{n_s}/{n}", ha="center", fontsize=9)

    bp = axes[1].boxplot(
        [phase_r.duration, phase_s.duration],
        tick_labels=["Real", "Sim"],
        patch_artist=True,
        widths=0.55,
        medianprops={"color": "black"},
    )
    for patch, c in zip(bp["boxes"], [REAL, SIM]):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
    axes[1].set_ylabel("에피소드 길이 (초)")
    axes[1].set_title("재생 시간")

    bp = axes[2].boxplot(
        [phase_r.n_frames, phase_s.n_frames],
        tick_labels=["Real 30 Hz", "Sim 9.3 Hz"],
        patch_artist=True,
        widths=0.55,
        medianprops={"color": "black"},
    )
    for patch, c in zip(bp["boxes"], [REAL, SIM]):
        patch.set_facecolor(c)
        patch.set_alpha(0.85)
    axes[2].set_ylabel("프레임 수")
    axes[2].set_title("기록 길이")
    fig.suptitle("수집 규모. Sim은 프레임이 적어도 재생 시간은 더 길다", fontsize=12, y=1.02)
    save(fig, "01_collection.png")
    _ = probe


def _box(ax, series, labels, colors, title, ylabel):
    bp = ax.boxplot(
        series,
        tick_labels=labels,
        patch_artist=True,
        widths=0.62,
        medianprops={"color": "black"},
        flierprops={"marker": "o", "markersize": 3, "alpha": 0.5},
    )
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.9)
    ax.set_title(title)
    ax.set_ylabel(ylabel)


def fig_hands() -> None:
    probe = pd.read_csv(DATA.parent / "sim_right" / "hand_domain_probe.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10.6, 3.8))
    order = [
        ("real", "l", REAL),
        ("real", "r", "#A0C4E8"),
        ("sim", "r", SIM),
        ("sim", "l", "#F2B6B0"),
    ]
    labels = ["Real\n왼손", "Real\n오른손", "Sim\n오른손", "Sim\n왼손"]
    colors = [c for *_, c in order]

    def take(metric):
        cols = []
        for ds, side, _ in order:
            cols.append(probe.loc[probe.ds == ds, f"{side}_{metric}"])
        return cols

    _box(axes[0], take("path"), labels, colors, "손바닥 이동 거리", "경로 길이 (m)")
    _box(axes[1], take("hand_std"), labels, colors, "손가락 관절 움직임", "관절별 표준편차 평균 (rad)")
    _box(axes[2], take("cl_span"), labels, colors, "네 손가락 닫힘 변화", "최대-최소 (rad)")
    fig.suptitle("학습 데이터에서 잡는 손은 Real 왼손, Sim 오른손이다", fontsize=12, y=1.03)
    save(fig, "02_hands.png")


def fig_command() -> None:
    probe = pd.read_csv(DATA.parent / "sim_right" / "hand_domain_probe.csv")
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.7))
    labels = ["Real\n양손", "Sim\n양손"]
    hold = [
        np.concatenate([probe.loc[probe.ds == "real", "l_action_hold"], probe.loc[probe.ds == "real", "r_action_hold"]]),
        np.concatenate([probe.loc[probe.ds == "sim", "l_action_hold"], probe.loc[probe.ds == "sim", "r_action_hold"]]),
    ]
    track = [
        np.concatenate([probe.loc[probe.ds == "real", "l_track"], probe.loc[probe.ds == "real", "r_track"]]),
        np.concatenate([probe.loc[probe.ds == "sim", "l_track"], probe.loc[probe.ds == "sim", "r_track"]]),
    ]
    _box(axes[0], hold, labels, [REAL, SIM], "팔 목표가 직전 값과 같은 비율", "비율")
    _box(axes[1], track, labels, [REAL, SIM], "팔 state–action RMSE", "RMSE (rad)")
    axes[0].set_ylim(-0.02, 0.55)
    fig.suptitle("명령 방식. Real은 매 프레임 새 목표, Sim은 목표를 유지한다", fontsize=12, y=1.03)
    save(fig, "03_command.png")


def fig_signs() -> None:
    eff = pd.read_csv(DATA / "shared_feature_effects.csv").dropna(subset=["real_d", "sim_d"])
    flip = eff.sign_flip.astype(bool) & (eff.real_d.abs() >= 0.3) & (eff.sim_d.abs() >= 0.3)
    same = (~flip) & (eff.real_d * eff.sim_d > 0) & (eff.real_d.abs() >= 0.4) & (eff.sim_d.abs() >= 0.4)
    other = ~(flip | same)
    fig, ax = plt.subplots(figsize=(6.4, 6.0))
    ax.axhline(0, color="#888", lw=0.7)
    ax.axvline(0, color="#888", lw=0.7)
    ax.scatter(eff.loc[other, "real_d"], eff.loc[other, "sim_d"], s=16, c="#C8C8C8", label=f"그 외 {int(other.sum())}개", zorder=2)
    ax.scatter(eff.loc[same, "real_d"], eff.loc[same, "sim_d"], s=28, c=OK, label=f"부호 같음 |d|≥0.4, {int(same.sum())}개", zorder=3)
    ax.scatter(eff.loc[flip, "real_d"], eff.loc[flip, "sim_d"], s=28, c=SIM, label=f"부호 반대 |d|≥0.3, {int(flip.sum())}개", zorder=4)
    highlights = [
        "novel_post_release_omega_max",
        "novel_finger_sync_at_grasplift_mean",
        "approach_speed_maxabs",
        "approach_track_err_std",
    ]
    for name in highlights:
        row = eff[eff.feature == name]
        if row.empty:
            continue
        x, y = float(row.real_d.iloc[0]), float(row.sim_d.iloc[0])
        ax.annotate(name.replace("novel_", ""), (x, y), textcoords="offset points", xytext=(6, 4), fontsize=7)
    lim = 1.7
    ax.plot([-lim, lim], [-lim, lim], ls="--", c="#AAAAAA", lw=0.8, label="y = x")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_xlabel("Real Cohen's d (성공 - 실패)")
    ax.set_ylabel("Sim Cohen's d (성공 - 실패)")
    ax.set_title("같은 이름 281개 피처의 성공 방향")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    ax.set_aspect("equal")
    save(fig, "04_feature_signs.png")


def fig_causes() -> None:
    summary = pd.read_csv(DATA / "cause_experiment" / "cause_summary.csv")
    closure = pd.read_csv(DATA / "cause_experiment" / "stride3_gap_closure.csv")
    order = [
        ("palm_jerk_rms", "손바닥 jerk"),
        ("approach_speed_maxabs", "접근 최고 속도"),
        ("post_omega_0p4s", "놓은 뒤 0.4초 각속도"),
        ("post_speed_0p4s", "놓은 뒤 0.4초 속도"),
        ("approach_track_std", "접근 추적 오차"),
        ("action_hold", "목표 유지 비율"),
        ("lift_closure_mean", "들기 중 닫힘"),
        ("finger_sync_grasplift", "손가락 sync"),
        ("carry_vy_mean", "운반 vy"),
    ]
    sub = closure.set_index("feature").loc[[k for k, _ in order]]
    labels = [lab for _, lab in order]
    vals = sub.fraction_closed_by_stride3.clip(lower=0).to_numpy() * 100
    colors = [REAL if v >= 50 else "#D0D0D0" for v in vals]
    fig, ax = plt.subplots(figsize=(8.2, 4.2))
    y = np.arange(len(labels))
    ax.barh(y, vals, color=colors, height=0.62)
    ax.set_yticks(y, labels)
    ax.set_xlabel("Real을 3프레임마다 남겼을 때 평균 간격이 닫힌 비율 (%)")
    ax.set_xlim(0, 100)
    ax.set_title("기록 속도만 바꿨을 때 줄어드는 차이")
    for i, v in enumerate(vals):
        ax.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=8)
    save(fig, "05_sampling_gap.png")

    feats = ["post_omega_0p4s", "open_omega_0p15s", "post_speed_0p4s", "approach_speed_maxabs", "finger_sync_grasplift"]
    nice = ["놓은 뒤 0.4초\n각속도", "여는 순간 0.15초\n각속도", "놓은 뒤 0.4초\n속도", "접근\n최고 속도", "손가락\nsync"]
    conds = [("real_native", "Real", REAL), ("real_stride3", "Real 3프레임", "#8FB8DC"), ("sim_native", "Sim", SIM)]
    fig, ax = plt.subplots(figsize=(8.6, 4.0))
    x = np.arange(len(feats))
    width = 0.24
    for i, (cond, lab, color) in enumerate(conds):
        ys = []
        for feat in feats:
            row = summary[(summary.feature == feat) & (summary.condition == cond)]
            ys.append(float(row.d_success_minus_fail.iloc[0]))
        ax.bar(x + (i - 1) * width, ys, width=width, color=color, label=lab)
    ax.axhline(0, color="#666", lw=0.7)
    ax.set_xticks(x, nice)
    ax.set_ylabel("Cohen's d (성공 - 실패)")
    ax.set_title("성공 방향은 프레임을 버려도 유지된다")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    save(fig, "06_label_direction.png")


def fig_hand_swap() -> None:
    summary = pd.read_csv(DATA / "cause_experiment" / "cause_summary.csv")
    feats = [
        ("approach_speed_maxabs", "접근 최고 속도"),
        ("approach_track_std", "접근 추적 오차"),
        ("carry_vy_mean", "운반 vy"),
        ("post_omega_0p4s", "놓은 뒤 각속도"),
        ("lift_closure_mean", "들기 중 닫힘"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.9), sharey=True)
    for ax, domain, title in (
        (axes[0], "real", "Real"),
        (axes[1], "sim", "Sim"),
    ):
        y = np.arange(len(feats))
        grasp, idle = [], []
        for feat, _ in feats:
            g = summary[(summary.feature == feat) & (summary.condition == f"{domain}_native")]
            h = summary[(summary.feature == feat) & (summary.condition == f"{domain}_idle_hand")]
            grasp.append(float(g.d_success_minus_fail.iloc[0]))
            idle.append(float(h.d_success_minus_fail.iloc[0]))
        ax.barh(y + 0.16, grasp, height=0.3, color=REAL if domain == "real" else SIM, label="잡는 손")
        ax.barh(y - 0.16, idle, height=0.3, color=IDLE, label="반대 손")
        ax.axvline(0, color="#666", lw=0.7)
        ax.set_yticks(y, [n for _, n in feats])
        ax.set_title(title)
        ax.set_xlabel("Cohen's d")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("반대 손에서는 성공을 가르던 관계가 사라진다", fontsize=12, y=1.02)
    save(fig, "07_idle_hand.png")


def main() -> None:
    fig_collection()
    fig_hands()
    fig_command()
    fig_signs()
    fig_causes()
    fig_hand_swap()
    print("wrote", OUT)


if __name__ == "__main__":
    main()
