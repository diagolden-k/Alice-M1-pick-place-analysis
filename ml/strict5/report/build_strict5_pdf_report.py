#!/usr/bin/env python3
"""Strict5-only stakeholder PDF: pool, gates, validations, leakage-free apply."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "report" / "figures"
OUT_PDF = ROOT / "report" / "Strict5_Stakeholders_Report.pdf"
DIAG = ROOT / "results" / "01_selection" / "strict_gate_diagnostics.csv"
SIZE = ROOT / "results" / "02_split_stress" / "size_sweep_summary.csv"
SHORTLIST_PNG = ROOT / "results" / "01_selection" / "strict_shortlist.png"

ACCENT = colors.HexColor("#1F4E79")
ACCENT_LIGHT = colors.HexColor("#E7EEF6")
SOFT = colors.HexColor("#F6F8FB")
LINE = colors.HexColor("#C5CED8")
MUTED = colors.HexColor("#555555")
NAVY = "#1F4E79"
TEAL = "#2A6F7F"
ORANGE = "#C46B2C"


def find_font() -> str:
    candidates = [
        Path(r"C:\Windows\Fonts\malgun.ttf"),
        Path("/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
    ]
    for path in candidates:
        if path.exists():
            pdfmetrics.registerFont(TTFont("Korean", str(path), subfontIndex=0))
            plt.rcParams["font.family"] = "Malgun Gothic" if "malgun" in path.name.lower() else "sans-serif"
            if "malgun" not in path.name.lower():
                from matplotlib import font_manager

                font_manager.fontManager.addfont(str(path))
                name = font_manager.FontProperties(fname=str(path)).get_name()
                plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return "Korean"
    raise FileNotFoundError("Korean font not found")


def styles(font: str) -> dict:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle("title", parent=base["Title"], fontName=font, fontSize=18, leading=24, textColor=ACCENT, alignment=1, spaceAfter=6),
        "sub": ParagraphStyle("sub", parent=base["Normal"], fontName=font, fontSize=10, leading=14, textColor=MUTED, alignment=1),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName=font, fontSize=14, leading=18, textColor=ACCENT, spaceBefore=8, spaceAfter=6),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=font, fontSize=11.5, leading=15, textColor=ACCENT, spaceBefore=8, spaceAfter=4),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName=font, fontSize=9.2, leading=13.4, spaceAfter=4),
        "cell": ParagraphStyle("cell", parent=base["Normal"], fontName=font, fontSize=7.8, leading=10.4),
        "head": ParagraphStyle("head", parent=base["Normal"], fontName=font, fontSize=7.8, leading=10.2, textColor=colors.white, alignment=1),
        "cap": ParagraphStyle("cap", parent=base["Normal"], fontName=font, fontSize=8, leading=11, textColor=MUTED, alignment=1, spaceBefore=2, spaceAfter=6),
        "call": ParagraphStyle("call", parent=base["Normal"], fontName=font, fontSize=9, leading=13, textColor=colors.HexColor("#16324F")),
    }


def P(text: str, style) -> Paragraph:
    return Paragraph(text, style)


def table(headers, rows, st, widths):
    data = [[P(h, st["head"]) for h in headers]]
    data += [[P(c, st["cell"]) for c in row] for row in rows]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT]),
                ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return t


def callout(text, st, width=174 * mm):
    inner = Table([[P(text, st["call"])]], colWidths=[width])
    inner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ACCENT_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.8, ACCENT),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return inner


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Korean", 8)
    canvas.setFillColor(MUTED)
    canvas.drawCentredString(A4[0] / 2, 11 * mm, f"Strict5 정리  |  {doc.page}")
    canvas.restoreState()


def save_fig(fig, name: str) -> Path:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return path


def make_figures(diag: pd.DataFrame) -> dict[str, Path]:
    paths = {}
    src = diag["source"].value_counts()
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    labels = ["기존 위상 피처 existing", "신규 물리 피처 novel"]
    vals = [int(src.get("existing", 0)), int(src.get("novel", 0))]
    bars = ax.barh(labels, vals, color=[NAVY, TEAL])
    for b, v in zip(bars, vals):
        ax.text(v + 4, b.get_y() + b.get_height() / 2, str(v), va="center", fontsize=10)
    ax.set_xlim(0, 380)
    ax.set_xlabel("개수")
    ax.set_title("피처풀 389 = existing 299 + novel 90")
    paths["pool"] = save_fig(fig, "pool_composition.png")

    mech = (
        diag.loc[diag["physics_ok"] == True, "mechanism"]  # noqa: E712
        .value_counts()
        .sort_values()
    )
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    ax.barh(mech.index, mech.values, color=NAVY)
    ax.set_xlabel("physics-ok 피처 수")
    ax.set_title("물리 허용 목록에 남은 149개의 기구 분포")
    paths["mech"] = save_fig(fig, "physics_ok_mechanisms.png")

    stages = ["풀", "물리 허용", "효과", "FDR", "STRICT"]
    counts = [389, 149, 125, 9, 5]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    ax.bar(stages, counts, color=[NAVY, "#3D6F99", "#5E8FB3", ORANGE, "#1B7A4E"])
    for i, v in enumerate(counts):
        ax.text(i, v + 6, str(v), ha="center", fontsize=9)
    ax.set_ylim(0, 460)
    ax.set_ylabel("남은 피처 수")
    ax.set_title("게이트 퍼널: 389 → 5")
    paths["funnel"] = save_fig(fig, "funnel.png")

    five = [
        "approach_track_err_std",
        "novel_finger_sync_at_grasplift_mean",
        "novel_lift_closure_slope",
        "novel_post_release_omega_max",
        "carry_right_vy_mean",
    ]
    sub = diag.set_index("feature").loc[five]
    short = ["접근 흔들림", "손가락 비동기", "리프트 슬립", "릴리스 각속도", "횡운반 속도"]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    x = range(len(short))
    w = 0.36
    ax.bar([i - w / 2 for i in x], sub["abs_d_explore"], width=w, color=NAVY, label="|Cohen's d| (explore)")
    ax.bar([i + w / 2 for i in x], sub["stab_freq"], width=w, color=TEAL, label="안정성 빈도")
    ax.axhline(0.55, color=ORANGE, ls="--", lw=1, label="효과 기준 0.55")
    ax.axhline(0.35, color="#A33B3B", ls=":", lw=1, label="안정 기준 0.35")
    ax.set_xticks(list(x))
    ax.set_xticklabels(short)
    ax.set_ylim(0, 1.7)
    ax.legend(fontsize=8, loc="upper right")
    ax.set_title("Strict5: 효과 크기와 선택 안정성")
    paths["effect"] = save_fig(fig, "strict5_effect_stability.png")

    size = pd.read_csv(SIZE)
    fig, ax = plt.subplots(figsize=(7.2, 3.1))
    ax.plot(size["n_test_target"], size["acc_mean"], "o-", color=NAVY, label="Acc 평균")
    ax.fill_between(size["n_test_target"], size["acc_q05"], size["acc_q95"], color=NAVY, alpha=0.15, label="q05–q95")
    ax.set_ylim(0.4, 1.05)
    ax.set_xlabel("테스트 에피소드 수")
    ax.set_ylabel("Accuracy")
    ax.set_title("Strict5 고정 · 층화 랜덤 80회")
    ax.legend(fontsize=8)
    paths["size"] = save_fig(fig, "size_sweep.png")

    names = ["일부 선별\nTest8 1회", "반복\n선택셋 학습", "40 전체 학습\n→ Test8", "48 전체\n층화 n=16", "48 전체\nLOO"]
    accs = [0.875, 0.819, 0.850, 0.884, 0.875]
    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    cols = [TEAL, TEAL, NAVY, NAVY, NAVY]
    bars = ax.bar(names, accs, color=cols)
    for b, v in zip(bars, accs):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Accuracy")
    ax.set_title("누수 제외 선별 vs 전체 적용")
    paths["leak"] = save_fig(fig, "leakage_vs_full.png")
    return paths


def add_glossary(story, st):
    """Plain-language decoder. Read this before the numeric sections."""
    story.append(P("0. 용어와 절차 — 처음 보는 사람용", st["h1"]))
    story.append(
        P(
            "아래 1–4장은 숫자만 적혀 있습니다. 이 장은 그 숫자에 나오는 말의 뜻, "
            "접근–후퇴 구간을 어떻게 나누는지, 물리 거름이 어떤 이름 규칙인지, "
            "게이트가 어떻게 작동하는지, 검증이 어떤 조건에서 무엇을 했는지를 따로 모아 둡니다.",
            st["body"],
        )
    )

    story.append(P("0.1 장면과 데이터", st["h2"]))
    story.append(
        table(
            ["말", "뜻"],
            [
                ["에피소드", "로봇이 병을 집어 박스에 넣는 시도를 한 번 녹화한 기록. 총 48번 (성공 27, 실패 21)."],
                ["성공 / 실패", "성공은 병이 세워진 채 끝난 시도. 실패는 넘어지는 등 그렇지 않은 시도."],
                ["위상", "한 시도를 시간 순서로 나눈 여섯 구간. 접근(approach) → 집기(grasp) → 들기(lift) → 오른쪽으로 옮기기(carry) → 내려놓기(place) → 손 떼고 물러나기(retreat)."],
                ["피처", "한 에피소드를 숫자 하나로 요약한 값. 예: 접근하는 동안 손끝이 얼마나 흔들렸는지. 풀에는 이런 숫자가 389개 있다."],
                ["existing", "관절 궤적을 위상별로 평균·표준편차·최댓값처럼 요약한 기존 299개."],
                ["novel", "넘어짐과 연결되도록 새로 정의한 물리량 90개. 손가락이 따로 노는지, 손을 뗀 뒤 회전이 큰지 등."],
                ["explore / confirm", "48개를 31 / 17로 나눈 것. 피처를 고르는 계산은 31개만 사용한다. 17개는 고른 뒤에 한 번만 채점하고, 그 점수를 보고 피처를 바꾸지 않는다."],
            ],
            st,
            [32 * mm, 142 * mm],
        )
    )

    story.append(P("0.2 접근부터 후퇴까지 어떻게 나누나", st["h2"]))
    story.append(
        P(
            "사람이 구간을 손으로 친 것이 아닙니다. 왼팔 손바닥 위치와 손 닫힘 값을 프레임마다 보고 "
            "<font face='Korean'>viz/phases.py</font>의 <font face='Korean'>estimate_phases</font>가 여섯 이름을 붙입니다. "
            "좌표는 몸통 기준입니다. +X가 앞, +Y가 왼쪽, +Z가 위입니다. "
            "손바닥은 관절 값으로 순기구학을 풀어 얻은 끝점이고, 손 닫힘은 손가락·엄지 명령 크기의 평균입니다. "
            "둘 다 7프레임 이동평균으로 부드럽게 한 뒤 경계를 찾습니다. 시간은 기록된 timestamp를 쓰고, "
            "시간이 비거나 거꾸로면 30 fps로 간주합니다.",
            st["body"],
        )
    )
    story.append(
        table(
            ["단계", "언제 시작하나", "언제까지인가"],
            [
                ["approach 접근", "기록의 첫 프레임", "손이 닫히기 시작한 프레임 직전"],
                ["grasp 집기", "손 닫힘이 높은 기준을 넘고 몇 프레임 유지될 때", "그 직후의 짧은 구간. 최소 6프레임 또는 전체 길이의 4%이고, 최고 높이보다 앞서 끝남"],
                ["lift 들기", "그 짧은 집기가 끝난 다음", "손을 쥐고 있는 동안 손바닥 높이(Z)가 가장 높은 프레임"],
                ["carry_right 오른쪽 운반", "그 최고 높이 다음", "내려놓기가 시작되기 전"],
                ["place 내려놓기", "최고점 이후, 높이가 충분히 내려가고 아래로 움직이기 시작할 때. 손을 펴는 시점이 더 이르면 그 시점", "후퇴가 시작되기 전"],
                ["retreat 후퇴", "손을 편 뒤, 손바닥이 왼쪽(+Y)으로 움직이기 시작할 때", "기록의 마지막 프레임"],
            ],
            st,
            [38 * mm, 68 * mm, 68 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "손 닫힘의 높은 기준은 ‘가장 펼쳤을 때’와 ‘가장 닫았을 때’ 사이 폭의 55% 지점, "
            "낮은 기준은 그 폭의 25% 지점입니다. 닫힘은 낮은 쪽에서 높은 쪽을 넘어 유지되면 집기 시작, "
            "집기 이후 높은 쪽에서 낮은 쪽 아래로 유지되면 손을 편 것으로 봅니다. "
            "유지 길이는 최소 3프레임, 또는 전체 길이의 약 1/80입니다. "
            "손을 너무 빨리 편 것으로 잡히면, 집기 시작부터 끝까지의 55% 지점을 손을 편 시점으로 대신 둡니다.",
            st["body"],
        )
    )
    story.append(
        P(
            "내려놓기 시작은 최고 높이에서 max(2 cm, 들어 올린 높이의 20%) 이상 내려왔고, "
            "그 순간 위아래 속도가 아래쪽일 때입니다. 그 조건이 손을 펴기 전에 없으면 손을 펴는 프레임을 씁니다. "
            "후퇴는 손이 다시 열린 상태에서 왼쪽 속도가 초속 1 cm를 넘기 시작할 때입니다. "
            "그런 프레임이 없으면 손을 편 뒤 남은 구간의 약 1/3 지점부터를 후퇴로 둡니다. "
            "경계가 겹쳐 빈 구간이 생기지 않도록, 집기·들기·운반·놓기·후퇴가 시간 순으로 최소 한 칸씩 밀리게 자릅니다.",
            st["body"],
        )
    )
    story.append(
        P(
            "손 닫힘이 거의 변하지 않으면(최대−최소가 0.001 미만) 이 규칙을 쓰지 않습니다. "
            "그때는 높이가 가장 높은 지점과 시간 비율로 같은 여섯 이름을 순서대로 나눕니다. "
            "Strict5 피처는 이렇게 붙은 구간 안에서만 평균·표준편차·기울기를 계산합니다.",
            st["body"],
        )
    )

    story.append(P("0.3 다섯 피처가 재는 것", st["h2"]))
    story.append(
        table(
            ["피처", "어느 구간", "재는 움직임", "클 때 실패와 연결되는 이유"],
            [
                ["approach_track_err_std", "접근", "실제 손끝이 목표 궤적에서 벗어난 양의 들쭉날쭉함(표준편차)", "병에 다가갈 때 손이 흔들리면 원하던대로 병을 잡지못해 놓았을 때 움직임이 예상을 벗어나게된다."],
                ["novel_finger_sync_at_grasplift_mean", "집어서 들기 직전", "손가락들이 서로 따로 움직이는 정도", "손가락이 한 박자로 닫히지 않으면 그립이 한쪽으로 기운다."],
                ["novel_lift_closure_slope", "들어 올리는 동안", "손이 닫힌 양이 시간에 따라 어떻게 변하는지(기울기)", "드는 동안 손이 풀리면 병이 미끄러진다."],
                ["novel_post_release_omega_max", "손을 편 직후", "손바닥이 회전하는 속도의 최댓값", "놓고나서 남은 회전이 병을 걷어차는 충격이 된다."],
                ["carry_right_vy_mean", "오른쪽으로 옮기는 동안", "좌우 방향 속도의 평균", "옆으로 움직이는 속도가 남으면 내려놓을 때 넘어지는 쪽으로 힘이 실린다."],
            ],
            st,
            [46 * mm, 28 * mm, 48 * mm, 52 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "이름 읽는 법. <b>std</b>는 들쭉날쭉함, <b>mean</b>은 평균, <b>max</b>는 최댓값, <b>slope</b>는 시간에 따른 기울기. "
            "<b>novel_</b>은 새로 만든 물리량, 나머지는 기존 은행입니다.",
            st["body"],
        )
    )

    story.append(P("0.4 물리 거름은 어떤 기준인가", st["h2"]))
    story.append(
        P(
            "physics-ok는 ‘성공/실패 라벨을 보고 고른 것’이 아닙니다. 피처 <b>이름만</b> 보고, "
            "넘어짐·집기·놓기와 연결되는 움직임인지 미리 정한 목록에 들어가는지 검사합니다. "
            "라벨을 모르므로 이 단계에서 점수를 부풀리지 않습니다. 389개 중 <b>149개</b>가 통과합니다. "
            "이후 ‘우연인가’ 검정은 이 149개만 동시에 봅니다.",
            st["body"],
        )
    )
    story.append(
        table(
            ["순서", "규칙", "빠지는 예", "남기는 이유"],
            [
                ["1. 즉시 탈락", "장부이거나 깨진 것으로 알려진 이름", "프레임 수, 소요 시간, 다시 연 횟수, 집기 시도 횟수", "움직임이 아니라 기록 자체"],
                ["2. 패턴 탈락", "n_ 로 시작, duration 으로 끝, global_z_range", "횟수·시간·전체 높이 범위", "혼자서는 왜 넘어졌는지 말하기 어려움"],
                ["3. 허용 목록", "아래 11개 기구의 이름 규칙에 맞음", "맞는 이름만 통과", "그 움직임이 넘어짐의 어느 단계인지 말할 수 있음"],
                ["4. 나머지 탈락", "위상 통계인데 3번에 없음. cand_/prop_/novel_ 인데 목록에 없음", "매핑되지 않은 일반 통계", "해석 문장이 없는 숫자는 숏리스트에 넣지 않음"],
            ],
            st,
            [24 * mm, 42 * mm, 52 * mm, 56 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(P("허용되는 11개 기구. 피처 이름이 해당 패턴이면 physics-ok입니다.", st["body"]))
    story.append(
        table(
            ["기구 이름", "어떤 움직임인가", "이름에 이런 조각이 있으면 통과"],
            [
                ["approach_stability", "다가갈 때 흔들림·속도·가속도", "approach_track_err, approach_speed, approach_acc, approach_joint_speed"],
                ["approach_aggressiveness", "다가갈 때 너무 빠른 진입", "approach_speed의 최댓값·평균·rms"],
                ["grasp_closure", "손을 닫는 방식, 손가락·엄지", "grasp_closure, novel_finger_, novel_thumb_"],
                ["lift_grip_slip", "들면서 그립이 풀리는지", "lift_closure, novel_lift_closure"],
                ["transport_lateral", "옮길 때 가로 방향 속도·이동", "carry_right_vx, vy, dy"],
                ["transport_vertical", "옮길 때 위아래 속도", "carry_right_vz, 손 뗀 뒤 vz"],
                ["place_tilt", "놓을 때 손바닥 기울기와 회전", "palm tip/pitch/roll, omega"],
                ["place_impact", "내려놓는 충격·수직 가속", "place의 높이·속도·가속도, place_az, impact"],
                ["release_open", "손을 펴는 타이밍", "open 시간, release 위치"],
                ["retreat_yank", "손 떼자마자 잡아채며 빠지는 동작", "retreat 속도, post_open, post_release speed/omega"],
                ["regrasp_attempt", "한 번에 못 쥐고 다시 닫는 시도", "regrasp, approach 중 닫힘 횟수·비율"],
            ],
            st,
            [38 * mm, 52 * mm, 84 * mm],
        )
    )

    story.append(P("0.5 게이트 조건 — 뜻, 작동, 효과", st["h2"]))
    story.append(
        P(
            "STRICT는 G1부터 G5를 <b>모두</b> 통과한 피처입니다. G6은 그 통과자들끼리 겹치는 말을 빼는 정리입니다. "
            "이번 실행에서 G6은 아무도 더 빼지 않아 5개가 그대로 숏리스트가 되었습니다. "
            "효과·우연·안정 계산은 explore 31개의 라벨만 씁니다. 안정성 리샘플만 48개 전체를 뽑는데, "
            "그래서 4장에서 그 부분을 누수로 다시 점검합니다.",
            st["body"],
        )
    )
    story.append(
        table(
            ["게이트", "무슨 뜻인가", "어떻게 작동하나", "이번 효과"],
            [
                ["G1 커버리지", "측정이 비어 있거나 항상 같은 값은 아닌가", "explore에서 숫자가 있는 비율이 80% 이상이고, 값이 상수이면 탈락", "풀에서 6개가 여기서 탈락"],
                ["G2 효과", "성공 묶음과 실패 묶음이 실제로 떨어져 있는가", "Cohen's d의 절대값이 0.55 이상. d는 (성공 평균 − 실패 평균) ÷ 두 집단의 공통 퍼짐. 0.5 안팎이면 중간 차이, 1 이상이면 두 평균이 퍼짐만큼 벌어짐", "149개 물리 허용 중 125개가 0.55 이상. Strict5는 1.07–1.49"],
                ["G3 우연 아님", "차이가 커 보여도 48개 근처에서는 운일 수 있다", "라벨을 2000번 섞어, 섞어도 |d|가 관측값 이상인 비율을 p로 둔다. 149개 가설을 한 번에 보므로 BH-FDR로 p를 q로 키운 뒤 q≤0.10만 통과. 풀 389개에 같은 FDR을 걸면 0개라, 검정 가족은 물리 149개로 한정했다", "125개 중 9개만 q≤0.10. 바로 아래 탈락은 q 0.107"],
                ["G4 안정성", "데이터를 조금 바꿔 뽑으면 사라지나", "전체를 층화해 65%만 80번 뽑는다. 각 번 |d|≥0.55인 물리 피처를 상관 0.70으로 정리한 뒤 상위 10개에 들어가면 1점. 80번 중 35% 이상이면 통과", "FDR 9개 중 5개만 빈도 0.35 이상. 1위는 97.5%"],
                ["G5 물리", "앞의 11개 기구 목록에 있는가", "이름 규칙. 라벨을 보지 않음", "389 → 149. STRICT는 이 안쪽만"],
                ["G6 비중복", "같은 말을 반복하지 않는가", "살아남은 것끼리 |상관|≥0.70이면 점수 높은 쪽만. 같은 기구는 2개까지. 평균과 rms처럼 복제된 정의는 하나 제거", "5개에서 추가 탈락 0. Strict5 = STRICT 통과 집합"],
            ],
            st,
            [24 * mm, 36 * mm, 78 * mm, 36 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "<b>Cohen's d</b>는 두 집단 평균 차이를 ‘그 값이 원래 얼마나 퍼져 있는지’로 나눈 값입니다. "
            "단위가 다르므로 피처끼리 비교할 수 있습니다. "
            "<b>순열 p</b>는 정답 라벨을 무작위로 뒤바꿔도 이 정도 차이가 나오는 비율입니다. 작을수록 운으로 보기 어렵습니다. "
            "<b>FDR q</b>는 그 p를 149번 동시에 시험한 벌점입니다. p가 0.003이어도 q는 0.07–0.08까지 올라갑니다. "
            "q≤0.10은 ‘이 가족 안에서 우연 통과를 대략 10% 수준으로 누르겠다’는 기준입니다. "
            "<b>상관 r</b>는 두 피처가 같이 움직이는 정도입니다. 절대값 1이면 사실상 같은 숫자입니다.",
            st["body"],
        )
    )

    story.append(P("0.6 모델이 예측하는 방식", st["h2"]))
    story.append(
        table(
            ["말", "뜻", "여기서의 역할"],
            [
                ["로지스틱 회귀", "다섯 숫자에 가중치를 곱해 더하고, 그 합을 0–1 점수로 바꾸는 직선 분류기", "성공/실패를 가리는 모델. 가중치를 읽어 어느 피처가 실패 쪽인지 말할 수 있다."],
                ["StandardScaler", "각 피처를 평균 0, 퍼짐 1로 맞춤", "단위가 다른 다섯 숫자를 같은 저울에 올림"],
                ["class_weight=balanced", "적은 쪽 클래스(실패 21개)를 더 무겁게 학습", "성공이 더 많아도 실패를 무시하지 않음. 라벨 비율을 기울여도 점수가 크게 안 무너짐"],
                ["C", "가중치가 커지는 것을 막는 강도. 클수록 훈련 데이터에 더 붙음", "train에서만 0.1, 0.3, 1, 3, 10 중 고름. 피처 목록은 바꾸지 않음"],
                ["임계값 0.5", "점수가 0.5 이상이면 성공으로 예측", "운영 비용을 바꾸지 않은 기본 컷"],
            ],
            st,
            [38 * mm, 78 * mm, 58 * mm],
        )
    )

    story.append(P("0.7 검증 — 어떤 조건으로 무엇을 했나", st["h2"]))
    story.append(
        P(
            "공통 조건: 피처를 다시 고르지 않는 검증은 Strict5 다섯 개를 고정합니다. "
            "각 분할의 train에서만 C를 고르고, test는 한 번만 예측합니다. "
            "정확도(Acc)는 맞힌 비율, 실패 recall은 실제 실패 중 실패라고 맞힌 비율, "
            "q05는 반복 중 하위 5% 지점, majority는 무조건 많은 쪽만 찍었을 때의 점수(대략 0.50–0.60)입니다.",
            st["body"],
        )
    )
    story.append(
        table(
            ["검증", "조건", "무엇을 하나", "그래서 아는 것"],
            [
                ["Confirm 1회", "explore 31로 C만 조정. confirm 17은 채점만", "고정된 5개로 17개를 한 번 예측", "고른 규칙을 그 분할에서 한 번 본 점수. 0.706. 일반화 상한이 아님"],
                ["LOO", "피처 고정. 48번 반복", "47개로 학습하고 뺀 1개를 맞춤", "한 개에 점수가 기대지 않는지. 0.875"],
                ["반복 holdout", "층화해 일부를 test로, 여러 번", "매번 train에서 C를 다시 고르고 test 채점", "분할 운을 평균한 값. 평균 0.899"],
                ["크기 스윕", "성공/실패 비율을 유지한 무작위 분할. n_test 4–24, 각 80번", "test 개수만 바꿈", "평균은 0.87–0.90으로 유지. 작은 test만 최솟값이 출렁임"],
                ["라벨 비율", "test에 실패 또는 성공을 의도적으로 많이 넣음. 40번", "클래스 구성만 바꿈", "비율보다 분포 차이가 더 아픈지. 평균 0.87–0.91"],
                ["쉬운/경계", "train으로 맞히기 쉬운 샘플, 또는 확률이 0.5 근처인 샘플을 test에. 40번", "난이도만 바꿈", "어떤 시도가 test에 들어가는지. 쉬운 쪽 약 0.92, 경계 약 0.83"],
                ["앞/뒤 순서", "에피소드 번호가 이른 것 또는 늦은 것을 test", "수집 순서를 세션 차이 대리로 사용. 1회", "앞부분만 학습하면 뒷부분 실패를 놓치는지"],
                ["KMeans", "다섯 피처 공간에서 3–5개 군집. 군집 하나를 통째로 test", "비슷한 동작 묶음을 학습에서 제외", "한 번도 안 본 동작 유형. 평균 0.84, 최악 0.556"],
                ["적대 분할", "층화로 시작한 뒤, 같은 라벨끼리 바꿔 치며 train과 test의 평균 피처 거리를 키움. 40번", "라벨 비율은 유지하고 분포만 벌림", "새 분포에 가까워질 때의 바닥. 0.73–0.78"],
                ["측정 노이즈", "train은 그대로. test 각 숫자에 ‘훈련 표준편차 × σ’ 크기의 무작위 오차. 40번", "추출이 흔들리면", "σ=1.0–1.5면 0.72–0.79"],
                ["고정 Test8", "미리 정한 8개(10, 15, 18, 26, 30, 34, 47, 48)를 test. 1회", "그 8개만 채점. 선별에는 이 8개의 정보가 남아 있을 수 있음", "1.000은 이 조건의 점추정. 누수를 뺀 점수와 다름"],
                ["Test8 제외 재선별", "위 8개를 고르는 계산에서 완전히 제거. 나머지 40개로만 게이트", "40개로 고른 5개를 40개로 학습해 8개만 채점. 65%만 쓰는 반복도 40번", "일부를 못 보고 골라도 되는지. 1회 0.875, 반복 평균 0.82–0.85"],
                ["누수 제외 5-fold", "층화 5겹, seed 42. 각 테스트 fold는 효과·순열·FDR·안정성에서 제외", "나머지 4겹에서만 Strict 숏리스트를 다시 고르고 C를 고른 뒤 그 fold를 한 번 채점", "48개 전원을 한 번씩 본 pooled Acc 0.896. fold 평균 0.896 ± 0.106"],
                ["에피소드 오분류", "Strict5 고정, 층화 test 80번. 비교로 train 안에서만 다시 고르는 자유 선별 24번", "각 에피소드가 test에 들어왔을 때 틀린 비율", "항상 틀리는 시도(2, 24, 44)와, 매번 다시 고르면 평균이 0.70대로 내려가는지"],
            ],
            st,
            [28 * mm, 50 * mm, 48 * mm, 48 * mm],
        )
    )

    story.append(P("0.8 나머지 용어", st["h2"]))
    story.append(
        table(
            ["용어", "뜻"],
            [
                ["층화", "성공/실패 비율이 train과 test에서 원본과 비슷하도록 나누는 것."],
                ["holdout", "일부를 학습에 넣지 않고 마지막 채점용으로 빼 두는 것."],
                ["LOO", "leave-one-out. 하나를 빼고 나머지로 학습해 그 하나를 맞히는 일을 전원에게 반복."],
                ["q05 / 중앙값", "반복 점수를 낮은 순으로 세울 때 5% 지점 / 한가운데. 평균만 보면 운 나쁜 분할이 가려진다."],
                ["balanced accuracy", "성공 맞힌 비율과 실패 맞힌 비율의 평균. 한 클래스만 맞추는 꼼수를 낮게 본다."],
                ["soft leakage", "confirm을 게이트에 넣지 않았어도, 같은 48개를 보고 피처를 만들고 같은 48개로 자랑하는 상태. Test8을 선별에서 빼는 것이 그 일부를 끊는 절차."],
                ["Jaccard", "두 번 고른 5개가 얼마나 같은지. 교집합 ÷ 합집합. 0.24면 목록이 자주 바뀐다는 뜻."],
                ["L2 거리", "다섯 피처를 표준화한 뒤 train 평균과 test 평균이 얼마나 떨어져 있는지. 크면 분포가 다르다는 신호."],
                ["σ (시그마)", "노이즈 크기. 1이면 test 흔들림이 그 피처의 훈련 표준편차만큼."],
                ["숏리스트", "게이트를 통과한 뒤 겹침을 정리해 남긴 최종 후보. Strict5가 그 5개."],
                ["STRICT", "G1–G5를 모두 통과. STRONG은 FDR 또는 p≤0.01과 더 낮은 안정성(0.25)으로 내려가는 예비 등급. 이번 본선별은 STRICT가 비지 않아 STRICT만 사용."],
            ],
            st,
            [36 * mm, 138 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        callout(
            "읽는 순서. 이 0장으로 말의 뜻을 잡고, 1장에서 풀이 무엇인지, 2장에서 누가 통과했는지, "
            "3장에서 검증 숫자, 4장에서 8개를 빼고 다시 고른 결과를 보면 됩니다.",
            st,
        )
    )
    story.append(PageBreak())


def build():
    font = find_font()
    st = styles(font)
    diag = pd.read_csv(DIAG)
    figs = make_figures(diag)
    story = []

    story.append(Spacer(1, 16 * mm))
    story.append(P("Strict5만 정리", st["title"]))
    story.append(P("피처풀 · 5개 선별 근거 · 검증 결과 · 누수 제외 후 전체 적용", st["sub"]))
    story.append(Spacer(1, 4 * mm))
    story.append(P("대상: ml/strict5  ·  데이터: 에피소드 48 (success 27 / fail 21)  ·  2026-12-13", st["sub"]))
    story.append(Spacer(1, 8 * mm))
    story.append(
        callout(
            "이 문서는 Strict5 다섯 피처만 다룹니다. "
            "처음 보는 사람은 <b>0장</b>에서 피처·물리 거름·게이트·검증 용어를 먼저 읽고, "
            "1–4장의 숫자를 보면 됩니다.",
            st,
        )
    )
    story.append(Spacer(1, 6 * mm))
    add_glossary(story, st)

    # 1
    story.append(P("1. 지금 피처풀에 무엇이 들어 있는가", st["h1"]))
    story.append(
        P(
            "Strict5가 고른 모집단은 에피소드 하나당 숫자로 집계된 <b>389개</b>입니다. "
            "궤적 CSV를 위상(approach → grasp → lift → carry → place → retreat, 나누는 규칙은 0.2)으로 나눈 뒤 "
            "만든 기존 피처 299개와, tip-over에 맞게 새로 정의한 물리 피처 90개를 합친 풀입니다.",
            st["body"],
        )
    )
    story.append(Image(str(figs["pool"]), width=165 * mm, height=60 * mm))
    story.append(P("그림 1. 선별에 넣은 피처풀 구성.", st["cap"]))
    story.append(
        table(
            ["묶음", "개수", "들어 있는 것"],
            [
                ["existing", "299", "위상별 속도·가속도·궤적 오차, cand_/prop_ 후보 통계. 관절 궤적을 에피소드 단위로 요약한 은행."],
                ["novel · tilt/omega", "44", "운반·놓기 구간 손바닥 tip/pitch/roll과 각속도."],
                ["novel · place impact", "21", "내려놓을 때 기울기·수직 가속도·충격. tilt 목록과 이름이 겹침."],
                ["novel · regrasp", "16", "다시 쥐기, 접근 중 닫힘 횟수·비율."],
                ["novel · finger", "14", "손가락 동기, 엄지 간격, grasp/lift 시점 동기."],
                ["novel · post-release", "7", "손 뗀 직후 선속·각속도."],
                ["novel · lift slip", "4", "들어 올리는 동안 손 닫힘 기울기·낙하·상관. 여섯 가족 합은 106이지만 겹침을 빼면 novel 90."],
            ],
            st,
            [38 * mm, 16 * mm, 120 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "389개를 그대로 쓰지 않습니다. 이름 규칙으로 tip-over / grasp–place 기구에 연결되는 것만 "
            "<b>physics-ok 149개</b>로 미리 좁힙니다. 개수·시간·상수처럼 깨진 bookkeeping, "
            "기구 태그가 없는 generic 위상 통계는 여기서 빠집니다. 이 149개가 이후 효과·FDR 검정의 가족입니다.",
            st["body"],
        )
    )
    story.append(Image(str(figs["mech"]), width=165 * mm, height=78 * mm))
    story.append(P("그림 2. physics-ok 149개의 기구 태그 분포 (strict_gate_diagnostics.csv).", st["cap"]))

    # 2
    story.append(P("2. 어떤 조건으로 5개를 남겼는가", st["h1"]))
    story.append(
        P(
            "통계는 <b>explore 31개만</b> 사용합니다. confirm 17개는 고른 뒤에 한 번 채점할 뿐, "
            "순위를 다시 매기는 데 쓰지 않습니다. 다섯 관문을 모두 통과해야 STRICT입니다.",
            st["body"],
        )
    )
    story.append(
        table(
            ["조건", "기준", "남기는 이유"],
            [
                ["G1 커버리지", "유한값 ≥80%, 비상수", "결측·상수 피처 제거"],
                ["G2 효과", "explore |Cohen's d| ≥ 0.55", "성공/실패를 실제로 벌리는 크기"],
                ["G3 우연 아님", "라벨 순열 2000회, 물리 가족 149개 안에서 BH-FDR q≤0.10", "여러 개를 동시에 볼 때 우연 통과를 억제"],
                ["G4 안정성", "층화 65% 리샘플 80회, 상관 정리 후 top-10 빈도 ≥ 0.35", "표본을 흔들어도 사라지지 않음"],
                ["G5 물리", "기구 allowlist", "해석 가능한 신호만"],
                ["G6 비중복", "서로 |r|&lt;0.70, 기구당 ≤2, mean/rms 클론 제거", "같은 말을 다섯 번 하지 않음"],
            ],
            st,
            [28 * mm, 78 * mm, 68 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "풀 389개에 FDR을 걸면 이번 표본에서는 <b>0개</b>가 통과합니다. "
            "그래서 STRICT의 우연 검정은 ‘물리 가족 149’ 안으로 한정했고, 전체 FDR은 진단용으로만 남겼습니다.",
            st["body"],
        )
    )
    story.append(Image(str(figs["funnel"]), width=165 * mm, height=68 * mm))
    story.append(P("그림 3. 389 → 149 → 125 → 9 → 5. G6에서 추가 탈락은 없어 STRICT 5 = 최종 숏리스트.", st["cap"]))
    story.append(Image(str(figs["effect"]), width=165 * mm, height=72 * mm))
    story.append(P("그림 4. 다섯 피처는 효과 기준 0.55와 안정 기준 0.35를 모두 넘습니다.", st["cap"]))
    if SHORTLIST_PNG.exists():
        story.append(Image(str(SHORTLIST_PNG), width=170 * mm, height=58 * mm))
        story.append(P("그림 5. 물리 허용 피처의 효과×안정 산점. 초록이 Strict5.", st["cap"]))

    story.append(P("2.1 남은 5개의 근거와 효과", st["h2"]))
    story.append(
        table(
            ["피처", "효과 |d|", "순열 p", "FDR q", "안정성", "혼자 LOO", "실패와 연결되는 움직임"],
            [
                ["approach_track_err_std", "1.15", "0.0035", "0.083", "0.975", "0.69", "접근할 때 손끝이 흔들림 → 접촉·넘어짐"],
                ["novel_finger_sync_at_grasplift_mean", "1.33", "0.0020", "0.074", "0.838", "0.77", "집고 드는 순간 손가락이 따로 놂 → 그립 불안정"],
                ["novel_lift_closure_slope", "1.07", "0.0030", "0.083", "0.800", "0.71", "드는 동안 손이 풀림 → 미끄러짐"],
                ["novel_post_release_omega_max", "1.24", "0.0005", "0.074", "0.762", "0.71", "손 뗀 뒤 각속도 피크 → 잡아채기·충격"],
                ["carry_right_vy_mean", "1.49", "0.0010", "0.074", "0.712", "0.75", "옆으로 미는 속도 → 놓을 때 남은 횡방향 관성"],
            ],
            st,
            [42 * mm, 16 * mm, 16 * mm, 16 * mm, 16 * mm, 16 * mm, 52 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "혼자 LOO는 그 피처 하나만으로 48개를 한 개씩 빼 맞힌 정확도입니다. "
            "다섯 개 모두 0.69–0.77이라, 조합 이전에 개별 신호로도 다수결(약 0.56)보다 높습니다. "
            "효과 크기는 0.55 기준의 약 2배입니다.",
            st["body"],
        )
    )
    story.append(
        P(
            "바로 아래에서 탈락한 예: novel_palm_roll_place_std (|d| 0.94, q 0.107), "
            "carry_right_vz_mean (0.85, q 0.107), novel_finger_sync_std (0.78, q 0.158). "
            "효과와 안정은 있어도 FDR q≤0.10을 넘지 못해 ‘우연이 아니다’에 넣지 않았습니다.",
            st["body"],
        )
    )

    story.append(PageBreak())

    # 3
    story.append(P("3. 어떤 검증을 했고 결과가 어떻게 나왔는가", st["h1"]))
    story.append(
        P(
            "Strict5 폴더의 검증은 세 파일 묶음입니다. 피처를 다시 고르지 않는 평가와, "
            "고르는 과정 자체를 빼 보는 평가가 분리되어 있습니다.",
            st["body"],
        )
    )
    story.append(
        table(
            ["파일", "검증", "피처를 다시 고르나"],
            [
                ["results/01_selection", "게이트 통과 직후 confirm 1회, LOO, 반복 holdout", "아니오. explore에서 고정 후 채점"],
                ["results/02_split_stress", "테스트 크기·분포·노이즈·순서·군집·적대 분할", "아니오. Strict5 고정, C만 train에서 튜닝"],
                ["results/03_test8_heldout", "Test8 8개를 선택에서 빼고 다시 선별한 뒤 Test8만 채점", "예. 40개만으로 게이트를 다시 돌림"],
                ["results/06_episode_errors", "에피소드가 test에 들어왔을 때 틀릴 확률. Strict5 고정 vs train에서만 다시 선별", "자유 선별만 train 안에서 다시 고름"],
            ],
            st,
            [42 * mm, 88 * mm, 44 * mm],
        )
    )

    story.append(P("3.1 선별 직후 (01_selection)", st["h2"]))
    story.append(
        table(
            ["지표", "값", "읽는 법"],
            [
                ["Confirm Acc (17개, 1회)", "0.706", "게이트 정직성. 이 분할의 한 번 채점"],
                ["LOO Acc (48개)", "0.875", "한 개씩 빼서 테스트"],
                ["반복 holdout 평균", "0.899 ± 0.066", "q05 0.821"],
            ],
            st,
            [48 * mm, 36 * mm, 90 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "Confirm 0.706은 ‘다섯 개를 골랐더니 최고 점수’라는 뜻이 아닙니다. "
            "같은 다섯 개로 분할만 바꾸면 LOO 0.875, 반복 평균 0.899까지 올라갑니다. "
            "n=17 한 번의 점수는 폭이 넓습니다.",
            st["body"],
        )
    )

    story.append(P("3.2 크기·특성 스트레스 (02_split_stress)", st["h2"]))
    story.append(
        P(
            "다섯 피처를 고정하고, train에서 C만 (0.1, 0.3, 1, 3, 10) 중 고른 뒤 test를 한 번 예측합니다. "
            "층화 랜덤은 크기마다 80회입니다.",
            st["body"],
        )
    )
    story.append(Image(str(figs["size"]), width=165 * mm, height=70 * mm))
    story.append(P("그림 6. 테스트 크기를 키워도 평균은 0.87–0.90. 작은 n에서만 하단(q05)이 넓습니다.", st["cap"]))
    story.append(
        table(
            ["n_test", "Acc 평균±표준편차", "q05", "최소", "실패 recall 평균"],
            [
                ["8", "0.897 ± 0.110", "0.750", "0.750", "0.899"],
                ["12", "0.886 ± 0.091", "0.746", "0.667", "0.890"],
                ["16", "0.884 ± 0.080", "0.750", "0.625", "0.895"],
                ["24", "0.871 ± 0.058", "0.792", "0.708", "0.874"],
            ],
            st,
            [24 * mm, 42 * mm, 24 * mm, 24 * mm, 40 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        table(
            ["프로토콜", "Acc", "이 검증이 보는 것"],
            [
                ["실패/성공 비율을 기울임", "0.87–0.91", "라벨 비율. balanced 가중치로 잘 버팀"],
                ["쉬운 샘플 / 경계 샘플", "약 0.92 / 0.83", "어떤 에피소드가 test인지"],
                ["앞부분·뒷부분을 test", "0.79–0.94", "수집 순서. early n=24는 0.792"],
                ["KMeans로 한 군집을 통째로 test", "평균 0.84, 최악 0.556", "한 번도 안 본 동작 묶음"],
                ["train–test 거리를 최대화", "0.734–0.775", "분포가 멀어질 때의 바닥"],
                ["test에만 노이즈 σ=1.0–1.5", "0.72–0.79", "피처 추출 오차"],
                ["고정 Test8 1회 (선택에 포함됐던 목록)", "1.000", "8개 점추정. 아래 4장과 구분"],
            ],
            st,
            [62 * mm, 36 * mm, 76 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        callout(
            "보고용 기본은 층화 랜덤 n_test=16의 <b>0.884 ± 0.080 (q05 0.750)</b>입니다. "
            "바닥으로 같이 적을 값은 적대 분할 평균 0.74, KMeans 최악 군집 0.556입니다. "
            "다수결 baseline은 0.50–0.60이라, 0.87은 그 위의 lift입니다.",
            st,
        )
    )

    story.append(P("3.3 에피소드별 오분류 (06_episode_errors)", st["h2"]))
    story.append(
        P(
            "Strict5를 고정한 채 층화 test에 그 에피소드가 들어왔을 때 틀릴 확률을 80회 측정했습니다. "
            "n_test는 4, 8, 12, 16, 20입니다. 같은 스크립트는 train 안에서만 게이트를 다시 돌려 top-5를 고르는 "
            "자유 선별(24회)도 같이 재었습니다.",
            st["body"],
        )
    )
    story.append(
        table(
            ["설정", "n=8", "n=12", "n=16", "n=20"],
            [
                ["Strict5 고정", "0.875", "0.870", "0.876", "0.874"],
                ["train에서만 다시 선별", "0.755", "0.722", "0.708", "0.704"],
            ],
            st,
            [48 * mm, 28 * mm, 28 * mm, 28 * mm, 28 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "크기 스윕(3.2)과 평균이 조금 다른 이유는 시드와 반복 수가 다른 별도 스크립트이기 때문입니다. "
            "방향은 같습니다. 고정 Strict5는 0.87대이고, 매 split마다 피처를 다시 고르면 0.70–0.84로 내려갑니다.",
            st["body"],
        )
    )
    story.append(
        P(
            "항상 틀리는 에피소드는 3개입니다. 성공 2, 성공 24, 실패 44. test 크기를 바꿔도 error rate가 약 1.0입니다. "
            "2와 24는 성공인데 접근·그립·리프트가 실패 쪽이고, 44는 실패인데 손가락 동기와 릴리스 각속도가 성공 쪽입니다. "
            "틀린 예측 중 성공을 실패로 본 비율은 57%, 실패를 성공으로 본 비율은 43%입니다.",
            st["body"],
        )
    )

    # 4
    story.append(P("4. 누수를 막고 일부에서만 골라도 되고, 전체에 적용하면", st["h1"]))
    story.append(
        P(
            "원래 Strict5는 같은 48개 안의 explore 통계로 골랐고, 안정성 bootstrap은 48개 전체를 "
            "리샘플합니다. 그래서 ‘고른 데이터와 자랑하는 데이터가 같다’는 soft leakage가 남습니다. "
            "이를 끊기 위해 고정 Test8 (에피소드 10, 15, 18, 26, 30, 34, 47, 48 · 실패 4 / 성공 4)을 "
            "<b>선별에서 완전히 빼고</b> 나머지 40개로만 게이트를 다시 돌렸습니다. "
            "스크립트는 code/test8_heldout_reselection.py, 결과는 results/03_test8_heldout 입니다.",
            st["body"],
        )
    )
    story.append(P("4.1 일부(40개)에서만 골랐을 때", st["h2"]))
    story.append(
        table(
            ["방법", "무엇을 했나", "Test8 Acc"],
            [
                ["One-shot", "40개 전체로 게이트 1회 → 그 5개로 40개를 학습 → Test8만 채점", "0.875 (balanced 0.875, 실패 recall 0.75)"],
                ["반복 · 선택셋 학습", "40 안의 65%만으로 40번 다시 선별하고, 그 선택셋으로만 학습", "평균 0.819 ± 0.123 (q05 0.625, 중앙 0.75)"],
                ["반복 · 40 전체 학습", "같은 방식으로 고른 피처를, 선택에 안 쓴 것까지 포함해 40 전체로 학습", "평균 0.850 ± 0.107 (q05 0.625, 중앙 0.875)"],
            ],
            st,
            [32 * mm, 78 * mm, 64 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "One-shot으로 다시 고른 5개는 approach_track_err_std, carry_right_vy_mean, "
            "novel_lift_closure_slope, novel_post_release_omega_max, cand_post_open_palm_speed 입니다. "
            "원래 Strict5의 novel_finger_sync_at_grasplift_mean 자리만 상관 정리에서 바뀌었고, "
            "원래 5개 자체는 40개 게이트에서도 <b>전원 STRICT 통과</b>입니다 "
            "(|d| 1.02–1.28, q 0.049, 안정성 0.50–0.97).",
            st["body"],
        )
    )
    story.append(
        P(
            "40번 반복하면 숏리스트가 자주 바뀝니다 (평균 Jaccard 0.24, 원래 5개 중 평균 2.35개만 포함). "
            "그래도 코어는 반복해서 살아남습니다. approach_track_err_std 80%, carry_right_vy_mean 50%, "
            "novel_lift_closure_slope 47.5%, novel_post_release_omega_max 35%. "
            "finger_sync만 22.5%로 가장 잘 교체됩니다. "
            "즉 ‘유일한 정답 5개’는 아니고, <b>일부를 빼도 0.82–0.88은 나오는 코어</b>입니다.",
            st["body"],
        )
    )

    story.append(P("4.2 누수 제외 5-fold", st["h2"]))
    story.append(
        P(
            "48개를 층화 5겹(seed 42)으로 나눴습니다. 각 겹의 테스트 9–10개는 효과크기, 순열검정, FDR, "
            "안정성 bootstrap에 넣지 않고, 나머지 약 38개에서만 Strict 게이트를 다시 돌렸습니다. "
            "C도 그 학습 겹 안에서만 고른 뒤 테스트 겹을 한 번 채점했습니다. "
            "순열은 1000회, bootstrap은 60회입니다.",
            st["body"],
        )
    )
    story.append(
        table(
            ["fold", "test", "다시 고른 5개", "Acc", "고정 Strict5 Acc"],
            [
                ["1", "10", "원래 Strict5 5개와 동일", "0.900", "0.900"],
                ["2", "10", "carry_vy 대신 cand_post_open_joint_speed", "0.800", "0.900"],
                ["3", "10", "omega 대신 novel_palm_roll_place_maxabs", "1.000", "1.000"],
                ["4", "9", "원래 Strict5 5개와 동일", "0.778", "0.778"],
                ["5", "9", "lift_slope 대신 carry_right_vz_mean", "1.000", "1.000"],
            ],
            st,
            [16 * mm, 16 * mm, 86 * mm, 28 * mm, 28 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        P(
            "다섯 fold 정확도의 평균은 <b>0.896 ± 0.106</b>입니다. "
            "48명을 한 번씩 모은 pooled Acc도 <b>0.896</b> (balanced 0.897, 실패 recall 0.905)입니다. "
            "다수결은 0.563입니다. 다섯 fold 모두 STRICT 등급으로 5개가 뽑혔고, "
            "approach_track_err_std와 novel_finger_sync_at_grasplift_mean은 5번 모두 들어갔습니다. "
            "같은 분할에 역사적 Strict5를 고정하면 pooled Acc는 0.917입니다. "
            "그 목록은 48개 전체를 보고 고른 것이라 누수 제외 점수가 아닙니다. "
            "상세는 results/04_leakage_free_5fold 입니다.",
            st["body"],
        )
    )

    story.append(P("4.3 그 결과를 전체에 적용하면", st["h2"]))
    story.append(Image(str(figs["leak"]), width=168 * mm, height=74 * mm))
    story.append(
        P(
            "그림 7. 청록은 Test8을 빼고 고른 경우, 남색은 그 피처 또는 원래 Strict5를 더 넓은 집합에 적용한 경우.",
            st["cap"],
        )
    )
    story.append(
        P(
            "일부에서 고른 피처를 <b>선택 풀 전체 40개로 학습</b>해 숨겨 둔 Test8에 적용하면 "
            "반복 평균이 0.819에서 <b>0.850</b>으로 올라가고, 한 번 고른 one-shot은 <b>0.875</b>입니다. "
            "고를 때 못 본 8개에서도 다수결(이 Test8은 0.50)보다 분명한 lift가 남습니다.",
            st["body"],
        )
    )
    story.append(
        P(
            "같은 다섯 피처(원래 Strict5)를 <b>48개 전체</b>에 고정해 적용한 결과는 3장의 숫자입니다. "
            "한 개씩 빼면 LOO <b>0.875</b>, 층화 랜덤 평균은 n=8에서 <b>0.897</b>, n=16에서 <b>0.884</b>, "
            "n=24에서 <b>0.871</b>입니다. 분포를 일부러 벌리면 0.73–0.78, 측정 노이즈 σ=1.5면 약 0.72까지 내려갑니다.",
            st["body"],
        )
    )
    story.append(
        callout(
            "구분해서 말할 숫자. "
            "누수를 막고 일부에서 고른 뒤 Test8에 적용하면 <b>0.875 (반복 평균 0.82–0.85)</b>. "
            "테스트 fold를 빼고 다시 고른 5-fold pooled Acc는 <b>0.896</b>. "
            "그 계열의 다섯 피처를 48개 전체에 적용하면 층화 평균 <b>0.87–0.90</b>, LOO <b>0.875</b>. "
            "원래 Strict5를 Test8에 그대로 넣으면 1.000이 나오지만, 그 목록은 Test8을 빼고 고른 것이 아니라서 "
            "누수 제외 성능으로 인용하지 않습니다. "
            "새 로봇·새 세션은 아직 이 48개 밖에 없습니다.",
            st,
        )
    )

    story.append(Spacer(1, 4 * mm))
    story.append(P("숫자 출처", st["h2"]))
    story.append(
        P(
            "01_selection/STRICT5_SELECTION_PROCESS_REPORT.md, strict_gate_diagnostics.csv, strict_shortlist_evals.csv · "
            "02_split_stress/STRICT5_SPLIT_STRESS_REPORT.md, size_sweep_summary.csv · "
            "03_test8_heldout/TEST8_HELDOUT_RESELECTION_REPORT.md, test8_acc_leakage_free_summary.json. "
            "재생성: python ml/strict5/report/build_strict5_pdf_report.py",
            st["body"],
        )
    )

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=16 * mm,
        rightMargin=16 * mm,
        topMargin=14 * mm,
        bottomMargin=16 * mm,
        title="Strict5 정리",
        author="Alice M1 IC-PBL",
    )
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    build()
