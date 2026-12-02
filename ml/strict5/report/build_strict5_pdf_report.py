#!/usr/bin/env python3
"""Build a stakeholder-facing PDF report for the Strict5 bundle."""

from __future__ import annotations

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
OUT_PDF = ROOT / "report" / "Strict5_Stakeholders_Report.pdf"
SHORTLIST_PNG = ROOT / "results" / "01_selection" / "strict_shortlist.png"
FONT_PATH = "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc"

ACCENT = colors.HexColor("#1F4E79")
ACCENT_LIGHT = colors.HexColor("#D6E3F0")
SOFT_BG = colors.HexColor("#F5F7FA")
WARN = colors.HexColor("#8B4513")
OK = colors.HexColor("#1B5E20")
MUTED = colors.HexColor("#555555")
LINE = colors.HexColor("#B0B8C4")


def register_fonts() -> str:
    pdfmetrics.registerFont(TTFont("Korean", FONT_PATH, subfontIndex=0))
    return "Korean"


def make_styles(font: str):
    base = getSampleStyleSheet()
    styles = {
        "cover_title": ParagraphStyle(
            "cover_title",
            parent=base["Title"],
            fontName=font,
            fontSize=22,
            leading=28,
            textColor=ACCENT,
            alignment=TA_CENTER,
            spaceAfter=8,
        ),
        "cover_sub": ParagraphStyle(
            "cover_sub",
            parent=base["Normal"],
            fontName=font,
            fontSize=12,
            leading=18,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceAfter=4,
        ),
        "h1": ParagraphStyle(
            "h1",
            parent=base["Heading1"],
            fontName=font,
            fontSize=15,
            leading=20,
            textColor=ACCENT,
            spaceBefore=14,
            spaceAfter=8,
            borderPadding=3,
        ),
        "h2": ParagraphStyle(
            "h2",
            parent=base["Heading2"],
            fontName=font,
            fontSize=12,
            leading=16,
            textColor=ACCENT,
            spaceBefore=10,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "body",
            parent=base["Normal"],
            fontName=font,
            fontSize=9.5,
            leading=14,
            alignment=TA_JUSTIFY,
            spaceAfter=5,
        ),
        "bullet": ParagraphStyle(
            "bullet",
            parent=base["Normal"],
            fontName=font,
            fontSize=9.5,
            leading=13.5,
            leftIndent=2,
            spaceAfter=2,
        ),
        "table_cell": ParagraphStyle(
            "table_cell",
            parent=base["Normal"],
            fontName=font,
            fontSize=8.2,
            leading=11,
            alignment=TA_LEFT,
        ),
        "table_head": ParagraphStyle(
            "table_head",
            parent=base["Normal"],
            fontName=font,
            fontSize=8.2,
            leading=11,
            textColor=colors.white,
            alignment=TA_CENTER,
        ),
        "callout": ParagraphStyle(
            "callout",
            parent=base["Normal"],
            fontName=font,
            fontSize=9.5,
            leading=13.5,
            textColor=colors.HexColor("#16324F"),
            alignment=TA_LEFT,
        ),
        "footer": ParagraphStyle(
            "footer",
            parent=base["Normal"],
            fontName=font,
            fontSize=8,
            textColor=MUTED,
            alignment=TA_CENTER,
        ),
        "caption": ParagraphStyle(
            "caption",
            parent=base["Normal"],
            fontName=font,
            fontSize=8,
            leading=11,
            textColor=MUTED,
            alignment=TA_CENTER,
            spaceBefore=3,
            spaceAfter=8,
        ),
        "kpi": ParagraphStyle(
            "kpi",
            parent=base["Normal"],
            fontName=font,
            fontSize=9,
            leading=12,
            alignment=TA_CENTER,
            textColor=ACCENT,
        ),
    }
    return styles


def p(text: str, style: ParagraphStyle) -> Paragraph:
    return Paragraph(text.replace("\n", "<br/>"), style)


def bullets(items: list[str], style: ParagraphStyle) -> ListFlowable:
    return ListFlowable(
        [ListItem(Paragraph(item, style), leftIndent=12, bulletColor=ACCENT) for item in items],
        bulletType="bullet",
        start="•",
        leftIndent=12,
        bulletFontName=style.fontName,
        bulletFontSize=9,
    )


def styled_table(headers: list[str], rows: list[list[str]], styles, col_widths) -> Table:
    head = [p(h, styles["table_head"]) for h in headers]
    body = [[p(c, styles["table_cell"]) for c in row] for row in rows]
    data = [head] + body
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), ACCENT),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("BACKGROUND", (0, 1), (-1, -1), colors.white),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, SOFT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.4, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    return table


def callout_box(text: str, styles, fill=ACCENT_LIGHT) -> Table:
    inner = Table([[p(text, styles["callout"])]], colWidths=[170 * mm])
    inner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), fill),
                ("BOX", (0, 0), (-1, -1), 0.8, ACCENT),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return inner


def kpi_row(styles) -> Table:
    cells = [
        ("Confirm Acc\n0.706", "선별 직후 1회 평가"),
        ("랜덤 분할\n~0.87–0.90", "층화 holdout 평균"),
        ("가혹 분할\n~0.73–0.78", "adversarial / 강한 노이즈"),
        ("누수 제외 Test8\n0.82–0.875", "재선별 후 기대 구간"),
    ]
    data = [[p(f"<b>{title}</b><br/><font size='8' color='#555555'>{sub}</font>", styles["kpi"]) for title, sub in cells]]
    t = Table(data, colWidths=[42.5 * mm] * 4)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), ACCENT_LIGHT),
                ("BOX", (0, 0), (-1, -1), 0.8, ACCENT),
                ("INNERGRID", (0, 0), (-1, -1), 0.4, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return t


def add_page_number(canvas, doc):
    canvas.saveState()
    canvas.setFont("Korean", 8)
    canvas.setFillColor(MUTED)
    canvas.drawCentredString(
        A4[0] / 2,
        12 * mm,
        f"Alice M1 Strict5 보고서  |  {doc.page}",
    )
    canvas.setStrokeColor(LINE)
    canvas.line(18 * mm, 16 * mm, A4[0] - 18 * mm, 16 * mm)
    canvas.restoreState()


def build():
    font = register_fonts()
    styles = make_styles(font)
    story = []

    # Cover
    story.append(Spacer(1, 28 * mm))
    story.append(p("Alice M1 Pick-and-Place", styles["cover_sub"]))
    story.append(p("Strict5 피처 선별 · 검증 · 기대 정확도 보고서", styles["cover_title"]))
    story.append(Spacer(1, 6 * mm))
    story.append(
        p(
            "대상 산출물: <b>ml/strict5</b><br/>"
            "한양대 ERICA MMT3007 IC-PBL  /  산업 파트너: Aei Robot<br/>"
            "작성 기준: 2026-12-02 (Asia/Seoul)",
            styles["cover_sub"],
        )
    )
    story.append(Spacer(1, 10 * mm))
    story.append(kpi_row(styles))
    story.append(Spacer(1, 8 * mm))
    story.append(
        callout_box(
            "<b>한 줄 요약.</b> Strict5는 389개 후보 피처에서 ‘효과·우연 아님·안정성·물리 해석·비중복’ "
            "게이트를 모두 통과한 5개 숏리스트입니다. 같은 데이터 안에서 층화 분할이면 대략 "
            "<b>87–90%</b>, 분포가 크게 달라지면 <b>73–78%</b>, 선택 누수를 뺀 Test8 평가에서는 "
            "<b>약 82–88%</b>를 기대할 수 있습니다. 화려한 94% 숫자는 selection leakage로 보고 "
            "채택하지 않았습니다.",
            styles,
        )
    )
    story.append(PageBreak())

    # 1. Problem
    story.append(p("1. 무엇을 풀었는가", styles["h1"]))
    story.append(
        p(
            "휴머노이드 <b>Alice M1</b>이 병을 집어 박스에 넣는 pick-and-place 궤적(CSV)만으로, "
            "에피소드가 <b>성공(success)</b>인지 <b>실패(tip-over 등 fail)</b>인지 가리는 "
            "해석 가능한 분류기를 만드는 것이 목표입니다. 비전·힘센서 없이 관절/손 궤적의 "
            "위상별 운동학 피처만 사용합니다.",
            styles["body"],
        )
    )
    story.append(
        styled_table(
            ["항목", "내용"],
            [
                ["데이터", "에피소드 48개 (success 27 / fail 21), 30 fps"],
                ["입력", "state/action 각 26관절 (양팔 7-DoF + 손 6-DoF)"],
                ["위상", "approach → grasp → lift → carry_right → place → retreat"],
                ["피처 풀", "기존 299 + novel 물리 90 = <b>389</b>"],
                ["모델", "Logistic Regression (L2, class_weight=balanced, StandardScaler)"],
                ["튜닝", "규제 강도 C만 train/explore에서 그리드 튜닝; 피처 목록은 게이트로 고정"],
            ],
            styles,
            [35 * mm, 135 * mm],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(
        p(
            "초기에는 전체 데이터로 ‘잘 가르는 피처’를 고른 뒤 같은 데이터로 점수를 매겨 "
            "정확도 ≈94%처럼 보였습니다. 이는 <b>선택 누수(selection leakage)</b>입니다. "
            "폴드마다 피처를 다시 고르면 약 67–71%로 떨어졌고, 그래서 Strict5는 "
            "‘점수가 예쁜 피처’가 아니라 ‘우연·불안정·비물리’를 걸러 낸 숏리스트로 설계되었습니다.",
            styles["body"],
        )
    )

    # 2. How made
    story.append(p("2. 어떤 방식으로 만들었는가", styles["h1"]))
    story.append(p("2.1 데이터 분할 원칙", styles["h2"]))
    story.append(
        bullets(
            [
                "Explore 31 / Confirm 17로 층화 분할. 게이트 통계는 <b>explore only</b>.",
                "Confirm은 최종 숏리스트를 <b>1회만</b> 평가 (재랭킹·재선별 금지).",
                "모델은 LogReg + 스케일링; 바꾸는 것은 C뿐, 피처 집합은 고정.",
            ],
            styles["bullet"],
        )
    )

    story.append(p("2.2 STRICT 다중 게이트 (389 → 5)", styles["h2"]))
    story.append(
        styled_table(
            ["게이트", "규칙", "목적"],
            [
                ["G1 Coverage", "explore에서 유한값 ≥80%, 비상수", "깨진/상수 피처 제거"],
                ["G2 Effect", "|Cohen's d| ≥ 0.55", "최소 효과 크기"],
                ["G3 FDR", "라벨 순열 2000회 → BH-FDR q≤0.10 (물리 가족 안)", "우연 억제"],
                ["G4 Stability", "bootstrap 선택 빈도 ≥ 0.35", "표본 흔들림에 안 사라짐"],
                ["G5 Physics", "tip-over / grasp–place 기구 allowlist", "해석 가능한 신호만"],
                ["G6 Non-redundant", "|r|&lt;0.70, 기구당 ≤2, 클론 제거", "중복·과대 가설 축소"],
            ],
            styles,
            [32 * mm, 72 * mm, 66 * mm],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(
        p(
            "퍼널 결과: Pool 389 → Physics-ok 149 → Effect 125 → FDR 9 → <b>STRICT 5</b>. "
            "G6에서 추가 탈락은 없어 Strict5 = STRICT 통과 집합 그 자체입니다.",
            styles["body"],
        )
    )

    story.append(p("2.3 Strict5 다섯 피처", styles["h2"]))
    story.append(
        styled_table(
            ["피처", "출처", "기구학 의미", "|d|", "안정성"],
            [
                ["approach_track_err_std", "existing", "접근 시 손끝 궤적 흔들림 → 접촉/넘어짐 위험", "1.15", "0.975"],
                ["novel_finger_sync_at_grasplift_mean", "novel", "집고 들 때 손가락 비동기 → 불안정 그립", "1.33", "0.838"],
                ["novel_lift_closure_slope", "novel", "리프트 중 손 닫힘 드리프트 → slip", "1.07", "0.800"],
                ["novel_post_release_omega_max", "novel", "손 뗀 뒤 각속도 피크 → yank / tip impulse", "1.24", "0.762"],
                ["carry_right_vy_mean", "existing", "횡방향 운반 속도 → place 모멘텀/토크", "1.49", "0.712"],
            ],
            styles,
            [52 * mm, 18 * mm, 58 * mm, 16 * mm, 16 * mm],
        )
    )
    story.append(Spacer(1, 4 * mm))

    if SHORTLIST_PNG.exists():
        img = Image(str(SHORTLIST_PNG), width=170 * mm, height=58 * mm)
        story.append(KeepTogether([img, p("그림 1. 효과크기×안정성 산점도(좌)와 Strict5 안정성 바차트(우).", styles["caption"])]))

    story.append(p("2.4 Locked5 · Strict5 · Plus3의 역할", styles["h2"]))
    story.append(
        styled_table(
            ["세트", "크기", "역할", "Confirm Acc"],
            [
                ["Locked5", "5", "leakage-safe 운영용 동결 베이스", "0.765"],
                ["Strict5", "5", "게이트 통과 대체/민감도 숏리스트", "0.706"],
                ["Plus3 (=Locked5+novel3)", "8", "사전등록 add-on 후보 (운영 claim용)", "0.941*"],
            ],
            styles,
            [48 * mm, 16 * mm, 78 * mm, 28 * mm],
        )
    )
    story.append(
        p(
            "* Plus3의 confirm 0.941은 같은 분할에서 점수가 높지만, confirm을 본 뒤 조합을 고른 "
            "soft peek 위험이 있어 <b>외부 신규 배치 전제 없이는 일반화 주장에 쓰지 않습니다</b>. "
            "Strict5는 Locked5를 대체하는 운영 동결본이 아니라, 게이트를 통과한 해석 가능 숏리스트입니다.",
            styles["body"],
        )
    )

    story.append(PageBreak())

    # 3. Validation
    story.append(p("3. 검증을 어떻게 했는가", styles["h1"]))
    story.append(
        p(
            "Strict5 번들은 선별 → 분할 스트레스 → 누수 제외 holdout 재선별의 <b>3단 검증</b>으로 "
            "구성됩니다. 코드와 결과물은 <font face='Korean'>ml/strict5/</font>에 정리되어 있습니다.",
            styles["body"],
        )
    )

    story.append(p("3.1 ① 선별 직후 1회 평가 (재랭킹 없음)", styles["h2"]))
    story.append(
        bullets(
            [
                "Explore에서 C만 튜닝 → Confirm 1회 Acc = <b>0.706</b>.",
                "LOO 0.875, 반복 holdout 평균 0.899 — confirm 점수가 화려하지 않아도 LOO/반복에서는 버팀.",
                "목적: ‘게이트 통과 = 최고 Acc’가 아님을 확인하고, 투명한 선별 규칙을 남김.",
            ],
            styles["bullet"],
        )
    )

    story.append(p("3.2 ② 테스트 크기·데이터 특성 스트레스", styles["h2"]))
    story.append(
        p(
            "피처를 Strict5로 <b>고정</b>한 채, 분할 방식만 바꿔 Acc가 어디까지 흔들리는지 측정했습니다. "
            "각 split마다 train에서만 C 튜닝 후 test 1회 예측.",
            styles["body"],
        )
    )
    story.append(
        styled_table(
            ["프로토콜", "설정", "Acc mean", "해석"],
            [
                ["층화 랜덤", "n_test 4→24, 각 80회", "0.897 → 0.871", "기댓값 안정, 작은 n만 하한 출렁임"],
                ["라벨 비율 편향", "fail/succ-heavy", "0.87–0.91", "비율보다 분포 이동이 더 아픔"],
                ["Hard / Easy", "경계 vs 쉬운 샘플", "0.83 / 0.92", "어떤 에피소드가 test인지가 점수에 직접 반영"],
                ["KMeans holdout", "k=3/4/5 군집 제외", "평균 ~0.84, 최악 0.556", "한 군집 통째 제외 시 급락 가능"],
                ["Adversarial", "train–test 거리 최대화", "0.73–0.78", "분포 이동 바닥선"],
                ["Test 노이즈", "σ=1.0–1.5", "~0.72–0.79", "측정/추출 오차가 커지면 점수 하락"],
                ["고정 Test8", "상대팀 고정 8개 1회", "1.000", "점추정·soft leakage → 과신 금지"],
            ],
            styles,
            [32 * mm, 42 * mm, 28 * mm, 68 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        callout_box(
            "<b>보고용 기본선.</b> 층화 랜덤 n_test≥12 (가능하면 16): 예) n=16 → "
            "Acc <b>0.884 ± 0.080</b> (q05 0.750). "
            "바닥선은 adversarial n=12 mean 0.740 / q05 0.500, 또는 KMeans 최악 군집 0.556.",
            styles,
        )
    )

    story.append(p("3.3 ③ Test8 제외 재선별 (누수 점검)", styles["h2"]))
    story.append(
        p(
            "원 Strict5는 같은 48개 배치의 explore 통계로 골랐고, 안정성 bootstrap이 전체 48을 "
            "포함해 <b>soft leakage</b>가 남습니다. 그래서 고정 Test8 "
            "(ep 10,15,18,26,30,34,47,48)을 선택에서 <b>완전히 빼고</b> 나머지 40으로만 다시 선별한 뒤 "
            "Test8 Acc를 측정했습니다.",
            styles["body"],
        )
    )
    story.append(
        styled_table(
            ["설정", "Acc", "의미"],
            [
                ["One-shot 재선별 → train 40 → Test8", "0.875", "누수 제외 선별의 primary 숫자"],
                ["40 seeds (65% 선택셋으로 재선별) → train 선택셋 → Test8", "mean 0.819 ± 0.123", "선택 불확실성 포함"],
                ["동일 선택 피처, train은 40 전체 → Test8", "mean 0.850 ± 0.107", "학습 표본을 키운 경우"],
                ["원 Strict5 (역사적 soft leakage) → Test8", "1.000", "비교용. ‘누수 없는 Acc’로 인용 금지"],
                ["Locked5 → Test8", "0.750", "동결 베이스 비교"],
            ],
            styles,
            [78 * mm, 42 * mm, 50 * mm],
        )
    )
    story.append(Spacer(1, 2 * mm))
    story.append(
        bullets(
            [
                "Test8을 빼도 원 Strict5 5개는 one-shot에서 전원 STRICT 통과.",
                "반복 선택에서 가장 자주 다시 뽑히는 피처: approach_track_err_std (80%).",
                "finger_sync만 숏리스트 빈도 22.5%로 가장 불안정 — 경쟁 피처에 밀릴 수 있음.",
                "숏리스트끼리 Jaccard ≈ 0.24 → ‘유일한 정답 5개’가 아니라 ‘반복적으로 살아남는 코어’로 읽어야 함.",
            ],
            styles["bullet"],
        )
    )

    story.append(PageBreak())

    # 4. Expected accuracy
    story.append(p("4. 어느 정도 정확도를 기대할 수 있는가", styles["h1"]))
    story.append(
        p(
            "숫자는 ‘한 줄 Acc’가 아니라 <b>상황별 기대 구간</b>으로 말하는 것이 맞습니다. "
            "아래는 Strict5(및 누수 제외 재선별) 기준으로 정리한 실무 가이드입니다.",
            styles["body"],
        )
    )
    story.append(
        styled_table(
            ["상황", "기대 Acc", "신뢰도 / 주의"],
            [
                ["같은 세션·비슷한 분포의 층화 holdout (n≥12)", "~87–90%", "보고용 기본. mean±std와 q05를 같이 제시"],
                ["쉬운 샘플 위주 / 고정 Test8 점추정", "0.92–1.00", "과신 위험. primary claim으로 쓰지 말 것"],
                ["누수 제외 재선별 후 고정 Test8", "0.82–0.875", "선택 누수를 줄인 현실적 holdout 추정"],
                ["분포 이동 (adversarial) / 강한 측정 노이즈", "~72–78%", "배포 전 바닥선. 세션 드리프트·추출 오차 점검"],
                ["한 군집을 통째로 본 적 없는 경우", "0.56까지 하락 가능", "소수 군집 커버리지 부족 시 급락"],
                ["Confirm 1회 (원 선별 직후)", "0.706", "게이트 정직성 지표. 일반화 상한이 아님"],
                ["외부 신규 로봇/물체/세션", "미확정", "유일한 진짜 일반화 검증. 피처 a priori 고정 후 재측정 필요"],
            ],
            styles,
            [58 * mm, 32 * mm, 80 * mm],
        )
    )
    story.append(Spacer(1, 4 * mm))
    story.append(p("4.1 믿어도 되는 것", styles["h2"]))
    story.append(
        bullets(
            [
                "전역 top-|d| → ~94%는 selection leakage이며, 정직한 프로토콜에서는 내려간다.",
                "Strict5 5개는 explore-only에서 효과·FDR·안정·물리를 동시에 통과했다.",
                "층화 랜덤에서는 n_test를 키워도 mean Acc가 ~0.87–0.90에 안정적이다.",
                "라벨 비율을 극단으로 기울여도 mean은 비슷하다 (class_weight=balanced의 효과).",
                "누수 제외 재선별에서도 코어 피처(접근 흔들림, 횡방향 운반, 리프트 슬립, 릴리스 ω)는 반복적으로 살아남는다.",
            ],
            styles["bullet"],
        )
    )
    story.append(p("4.2 아직 미지수인 것", styles["h2"]))
    story.append(
        bullets(
            [
                "새 에피소드 배치에서의 정확도 (soft leakage가 남아 있음).",
                "다른 병·마찰·속도 스케줄·세션으로의 도메인 이동.",
                "confirm n=17의 넓은 불확실성 구간 — 한 숫자만으로 제품 KPI를 고정하기 어려움.",
                "임계값·비용(실패 놓침 vs 과잉 경고)을 바꾼 운영점.",
            ],
            styles["bullet"],
        )
    )

    story.append(p("4.3 이해관계자용 메시지", styles["h2"]))
    story.append(
        callout_box(
            "<b>“약 90%가 나오나요?”</b> — 비슷한 분포의 층화 분할에서는 <b>평균 87–90%</b>를 "
            "기대해도 됩니다. 다만 그 숫자는 ‘항상 보장’이 아니라 <b>조건이 맞을 때의 기댓값</b>입니다.<br/><br/>"
            "<b>“안전한 하한은?”</b> — 분포가 어긋나거나 측정 노이즈가 크면 <b>70%대 중반</b>, "
            "운이 나쁜 군집 holdout에서는 <b>50%대</b>까지 떨어질 수 있습니다.<br/><br/>"
            "<b>“다음에 무엇을 하면?”</b> — Strict5(또는 Plus3)를 <b>사전 고정</b>하고 새 에피소드에서 "
            "계수만 재학습·재채점하는 것이 일반화 claim의 올바른 다음 단계입니다.",
            styles,
        )
    )

    # 5. Artifacts
    story.append(p("5. 산출물·재현", styles["h1"]))
    story.append(
        styled_table(
            ["경로", "내용"],
            [
                ["ml/strict5/frozen/STRICT5_FEATURES.json", "Strict5 피처 동결 정의"],
                ["ml/strict5/results/01_selection/", "게이트 선별 리포트·진단 CSV·숏리스트 그림"],
                ["ml/strict5/results/02_split_stress/", "크기·특성 스트레스 상세 표"],
                ["ml/strict5/results/03_test8_heldout/", "누수 제외 재선별 빈도·Test8 Acc"],
                ["ml/strict5/code/*.py", "위 세 단계를 재실행하는 스크립트"],
            ],
            styles,
            [72 * mm, 98 * mm],
        )
    )
    story.append(Spacer(1, 3 * mm))
    story.append(
        p(
            "재실행 예: <font size='8'>python ml/strict5/code/select_strict_feature_shortlist.py</font> → "
            "<font size='8'>strict5_split_stress.py</font> → "
            "<font size='8'>test8_heldout_reselection.py</font>. "
            "데이터 캐시(augmented_feature_cache.csv, novel_physics_features.csv)는 "
            "레포 ml/outputs/를 가정합니다.",
            styles["body"],
        )
    )

    story.append(p("6. 결론", styles["h1"]))
    story.append(
        p(
            "Strict5는 <b>389 → 149 → 125 → 9 → 5</b> 퍼널에서, 우연과 비물리를 걸러 낸 "
            "해석 가능 피처 숏리스트입니다. 검증은 (1) confirm 1회, (2) 분할 크기·특성 스트레스, "
            "(3) Test8 제외 재선별로 구성했고, 기대 정확도는 "
            "<b>유사 분포 87–90% / 누수 제외 holdout 82–88% / 가혹 조건 70%대</b>로 "
            "상황별로 다르게 읽어야 합니다. 운영 claim은 여전히 Locked5(또는 사전등록 Plus3) + "
            "외부 에피소드 기준으로 가져가는 것이 프로토콜에 맞습니다.",
            styles["body"],
        )
    )
    story.append(Spacer(1, 6 * mm))
    story.append(
        p(
            "본 보고서는 ml/strict5 번들의 기존 결과 파일만을 요약·재구성한 이해관계자용 문서입니다. "
            "수치의 원천은 STRICT5_SELECTION_PROCESS_REPORT, STRICT5_SPLIT_STRESS_REPORT, "
            "TEST8_HELDOUT_RESELECTION_REPORT입니다.",
            styles["caption"],
        )
    )

    doc = SimpleDocTemplate(
        str(OUT_PDF),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=20 * mm,
        title="Alice M1 Strict5 Stakeholders Report",
        author="Alice M1 IC-PBL",
    )
    doc.build(story, onFirstPage=add_page_number, onLaterPages=add_page_number)
    print(f"Wrote {OUT_PDF}")


if __name__ == "__main__":
    build()
