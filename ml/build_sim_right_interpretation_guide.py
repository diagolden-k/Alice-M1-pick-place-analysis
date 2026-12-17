#!/usr/bin/env python3
"""Generate standalone, reader-friendly Interpretation Guide (MD + PDF) and update the Final ZIP package.

Outputs inside `Alice_M1_Sim_Final_Clustering_Q2Plus_Package/`:
  - Alice_M1_Sim_Interpretation_Guide.md
  - Alice_M1_Sim_Interpretation_Guide.pdf
  - Updated README.md & Alice_M1_Sim_Final_Clustering_Q2Plus_Package.zip
"""

from __future__ import annotations

import zipfile
from pathlib import Path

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
PKG_DIR = ROOT / "ml" / "outputs" / "sim_right" / "Alice_M1_Sim_Final_Clustering_Q2Plus_Package"
FIG_DIR = PKG_DIR / "figures"
ZIP_PATH = ROOT / "ml" / "outputs" / "sim_right" / "Alice_M1_Sim_Final_Clustering_Q2Plus_Package.zip"

RL_EMERALD = colors.HexColor("#0E6251")
RL_TEAL = colors.HexColor("#148F77")
RL_MINT = colors.HexColor("#E8F6F3")
RL_SOFT = colors.HexColor("#F7FAF9")
RL_WARM = colors.HexColor("#FEF5E7")
RL_ORANGE = colors.HexColor("#D35400")
RL_LINE = colors.HexColor("#CFD8DC")
RL_MUTED = colors.HexColor("#546E7A")
RL_DARK = colors.HexColor("#1B2631")


def register_fonts() -> tuple[str, str]:
    reg = Path(r"C:\Windows\Fonts\malgun.ttf")
    bold = Path(r"C:\Windows\Fonts\malgunbd.ttf")
    pdfmetrics.registerFont(TTFont("Malgun", str(reg)))
    if bold.exists():
        pdfmetrics.registerFont(TTFont("MalgunBold", str(bold)))
        return "Malgun", "MalgunBold"
    return "Malgun", "Malgun"


def make_styles(reg: str, bold: str) -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "kicker": ParagraphStyle("kicker", parent=base["Normal"], fontName=bold, fontSize=8.5, textColor=RL_TEAL, spaceAfter=2),
        "title": ParagraphStyle("title", parent=base["Title"], fontName=bold, fontSize=17.5, leading=23.0, textColor=RL_DARK, alignment=0, spaceAfter=4),
        "sub": ParagraphStyle("sub", parent=base["Normal"], fontName=reg, fontSize=9.2, leading=13.2, textColor=RL_MUTED, spaceAfter=8),
        "h1": ParagraphStyle("h1", parent=base["Heading1"], fontName=bold, fontSize=12.6, leading=16.5, textColor=RL_EMERALD, spaceBefore=7, spaceAfter=4),
        "h2": ParagraphStyle("h2", parent=base["Heading2"], fontName=bold, fontSize=10.3, leading=13.8, textColor=RL_DARK, spaceBefore=5, spaceAfter=2.5),
        "body": ParagraphStyle("body", parent=base["Normal"], fontName=reg, fontSize=9.2, leading=14.2, textColor=RL_DARK, spaceAfter=4.5),
        "bullet": ParagraphStyle("bullet", parent=base["Normal"], fontName=reg, fontSize=9.0, leading=13.6, textColor=RL_DARK, leftIndent=11, firstLineIndent=-7, spaceAfter=3.0),
        "cap": ParagraphStyle("cap", parent=base["Normal"], fontName=reg, fontSize=7.8, leading=10.8, textColor=RL_MUTED, alignment=1, spaceBefore=2, spaceAfter=6),
        "box": ParagraphStyle("box", parent=base["Normal"], fontName=reg, fontSize=8.9, leading=13.6, textColor=RL_DARK),
        "tbl": ParagraphStyle("tbl", parent=base["Normal"], fontName=reg, fontSize=7.8, leading=10.5, textColor=RL_DARK),
        "tbl_b": ParagraphStyle("tbl_b", parent=base["Normal"], fontName=bold, fontSize=7.8, leading=10.5, textColor=RL_DARK),
        "tbl_h": ParagraphStyle("tbl_h", parent=base["Normal"], fontName=bold, fontSize=7.8, leading=10.5, textColor=colors.white),
    }


def make_table(headers: list[str], rows: list[list[str]], col_widths: list[float], st: dict, hi: list[int] | None = None) -> Table:
    data = [[Paragraph(h, st["tbl_h"]) for h in headers]]
    hi_set = set(hi or [])
    for idx, row in enumerate(rows):
        sk = "tbl_b" if idx in hi_set else "tbl"
        data.append([Paragraph(str(c), st[sk]) for c in row])
    t = Table(data, colWidths=col_widths, repeatRows=1)
    cmds = [
        ("BACKGROUND", (0, 0), (-1, 0), RL_EMERALD),
        ("GRID", (0, 0), (-1, -1), 0.4, RL_LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4.5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4.5),
        ("TOPPADDING", (0, 0), (-1, -1), 3.8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3.8),
    ]
    for idx in range(len(rows)):
        bg = RL_MINT if idx in hi_set else (RL_SOFT if idx % 2 == 1 else colors.white)
        cmds.append(("BACKGROUND", (0, idx + 1), (-1, idx + 1), bg))
    t.setStyle(TableStyle(cmds))
    return t


def callout_box(html_text: str, st: dict, warm: bool = False, width: float = 174 * mm) -> Table:
    bg = RL_WARM if warm else RL_MINT
    bd = RL_ORANGE if warm else RL_TEAL
    t = Table([[Paragraph(html_text, st["box"])]], colWidths=[width])
    t.setStyle(
        TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), bg),
            ("BOX", (0, 0), (-1, -1), 0.85, bd),
            ("LEFTPADDING", (0, 0), (-1, -1), 9),
            ("RIGHTPADDING", (0, 0), (-1, -1), 9),
            ("TOPPADDING", (0, 0), (-1, -1), 6.5),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6.5),
        ])
    )
    return t


def scaled_image(path: Path, max_w: float = 174 * mm, max_h: float = 72 * mm) -> Image:
    img = Image(str(path))
    iw, ih = float(img.imageWidth), float(img.imageHeight)
    sc = min(max_w / iw, max_h / ih)
    img.drawWidth = iw * sc
    img.drawHeight = ih * sc
    return img


def write_interpretation_md(out_md: Path) -> None:
    md = """# Alice M1 Sim 클러스터링 & 수행 품질 점수(`Q2_Plus`) 친절한 해석 가이드

> 이 문서는 **숫자나 수식에 익숙하지 않은 독자도** “로봇이 왜 실패했는지”, “같은 성공 안에서도 무엇이 다른지”, “이 점수를 현장에서 어떻게 읽어야 하는지”를 한눈에 이해할 수 있도록 본 보고서에서 **해석 부분만 따로 떼어 자세히 풀어 쓴 별책 가이드**입니다.

---

## 1. 먼저 큰 그림부터: 분류 · 클러스터링 · 점수는 무엇이 다른가요?

시험에 비유하면 세 가지 분석의 역할은 완전히 다릅니다.

| 분석 | 시험 비유 | 답하는 질문 | 이 프로젝트에서의 역할 |
|---|---|---|---|
| **분류 (`F_QUIET`)** | 합격 / 불합격 판정 | *"병이 섰는가, 넘어졌는가?"* | 결과(Success / Fail)만 예측 |
| **클러스터링 (`J0~J2`, `S0~F0`)** | **오답 유형 분류** | *"어떤 종류의 실수(또는 동작 스타일)인가?"* | 조기 이동 vs 운반 붕괴 vs 미세 접촉 구분 |
| **품질 점수 (`Q2_Plus`, 0~100점)** | **세부 채점표** | *"합격/불합격 안에서도 얼마나 깔끔했는가?"* | 정석 성공(93점)과 아슬아슬한 성공(54점) 구분 |

즉, 분류기가 “성공”이라고 맞혀도 **운이 좋아서 겨우 성공한 동작**일 수 있고, “실패”라고 맞혀도 **로봇 팔 동작 자체는 완벽했는데 마지막 미세 접촉에서 넘어진 동작**일 수 있습니다. 클러스터링과 `Q2_Plus`는 바로 이 **과정의 질(Quality)**과 **실패의 원인(Cause)**을 설명하기 위해 존재합니다.

---

## 2. 우리가 측정한 8가지 물리 신호, 쉬운 말로 풀면?

어려운 영어 변수명을 로봇 팔·손 동작의 일상어로 번역하면 다음과 같습니다.

| 쉬운 이름 | 실제 변수명 | 로봇에서 무슨 뜻인가요? | 높을 때 / 낮을 때 |
|---|---|---|---|
| **접근 안정성** | `approach_speed_maxabs` | 병을 잡으러 다가갈 때 손이 너무 빠르게 들이받듯 접근하지 않는지 | **느리고 차분할수록 좋음** |
| **파지 적정성** | `grasp_max_hand_closure` | 손가락을 너무 과하게 쥐어짜거나 헛잡지 않았는지 | **과닫힘이 적을수록 좋음** |
| **운반 수평 유지력 (`K`)** | `rep_hold_cancel` | 팔을 옮기는 동안 어깨·팔꿈치·손목의 회전이 서로 상쇄되어 손바닥이 안 흔들리는지 | **상쇄율이 높을수록 좋음** |
| **팔꿈치-손목 협응 (`C`)** | `rep_hold_elbow_wrist` | 운반할 때 팔꿈치와 손목이 부드럽게 박자를 맞춰 움직이는지 | **협응이 높을수록 좋음** |
| **개방 병진 충격 (`E`)** | `log_release_trans_energy` | 손을 펼치는 순간 손바닥이 옆/위아래로 휙 움직여 병에 충격을 주지 않는지 | **에너지가 작을수록 좋음** |
| **개방 회전 충격 (`ω`)** | `novel_omega_place_maxabs` | 병을 내려놓는 순간 손목이 확 비틀리거나 돌아가지 않는지 | **각속도가 작을수록 좋음** |
| **조기 이동 게이트** | `palm_motion_onset` | **손가락이 병에서 다 떨어지기도 전에 팔을 먼저 빼버렸는지** (치명적 실수) | **다 편 뒤 움직여야 좋음** |
| *(참고)* 개방 기울기 | `rep_rel_tilt_deg` | 잡았을 때보다 놓을 때 손바닥이 몇 도 기울어졌는지 *(군집 해석 전용)* | 자세 프로파일 참고용 |

---

## 3. 클러스터링 상세 해석: 로봇은 왜, 어떻게 실패하는가?

![실패 원인의 3단 계층 구조 및 J0 내부 실패 해부](figures/fig5_failure_hierarchy_and_j0_breakdown.png)

### 3.1 전체 43편 통합 군집 (`J2 → J1 → J0`): 실패 원인의 3단 계층

라벨(성공/실패 정답)을 전혀 알려주지 않고 6개 물리량만으로 로봇 동작을 묶었더니, 놀랍게도 **치명도 순서대로 3개의 명확한 그룹**이 자동으로 나뉘었습니다.

1. **`J2` — 조기 이동 · 고충격 개방형 (6편, 성공률 0%, 평균 21.2점)**
   - **해당**: `EP34, EP46, EP50, EP51, EP53, EP55`
   - **무슨 일이 벌어졌나?**: 6편 **전원(100%)**이 손가락이 완전히 펴지기도 전에 **평균 0.81초 먼저 팔을 움직였습니다.** 사람으로 치면 물병을 테이블에 놓으면서 **손을 다 떼기도 전에 팔을 확 치워버려 병을 쓰러뜨린 것**과 똑같습니다.
   - **결론**: 이 패턴이 나오면 **6편 중 6편이 예외 없이 실패**합니다. 로봇 제어기에서 "손가락 개방 완료 → 0.2초 대기 → 팔 후퇴" 규칙만 넣어도 즉시 없앨 수 있는 **가장 확실한 1순위 개선 대상**입니다.

2. **`J1` — 운반 불안정 · 과닫힘형 (10편, 성공률 20%, 평균 51.3점)**
   - **해당**: 실패 8편(`EP14, 23, 25, 26, 40, 41, 45, 47`) + 성공 2편(`EP48, 49`)
   - **무슨 일이 벌어졌나?**: `J2`처럼 손을 일찍 빼는 실수는 전혀 없었습니다(`조기이동 게이트 = 100점`). 대신 병을 들고 옮기는 **운반 구간에서 팔 관절의 수평 유지력(`K`)과 협응이 무너지고**, 손가락을 과하게 쥐어짜는 **과닫힘**이 나타났습니다.
   - **재미있는 예외 (`EP48`, `EP49`)**: 같은 `J1`인데도 이 두 편은 성공했습니다. 세부 점수를 보니 **운반·파지는 거칠었지만, 마지막 내려놓기(개방)가 비교적 부드러워서(67~74점) 운 좋게 버틴 '아슬아슬한 성공'**이었습니다.

3. **`J0` — 정상 · 안정 동작형 (27편, 성공률 55.6%, 평균 74.1점)**
   - **해당**: 정석 성공(`S0`) **10편 전원** + 보정 성공(`S1`) 5편 + 미세·경계 실패(`F1`) 12편 (**명확 결함 실패 `F0`는 0편!**)
   - **가장 중요한 질문: “정상 군집(`J0`)인데 왜 12편이나 실패했나요?”**
     - 위 **그림 5-B**를 보면 12편의 실패가 점선(55점)을 기준으로 **정확히 반반(6편 vs 6편)**으로 갈립니다.
     - **상단 6편 (`EP38, 17, 13, 35, 37, 16` · 34~50점) — 숨은 단일 결함 실패**: 6개 피처 전체 평균으로는 `J0`에 묶였지만, 실제로는 **접근 과속(`0점`) 또는 조기 이동(`14~50점`)이라는 치명적인 한 방**이 있었습니다. `Q2_Plus` 점수가 이를 정확히 잡아내어 50점 미만으로 경고합니다.
     - **하단 6편 (`EP29, 18, 19, 42, 22, 11` · 70~84점) — 관절 로그상 진짜 미세·경계 실패**: 팔·손 관절 움직임만 보면 정석 성공과 거의 구별되지 않습니다. 이는 **관절 각도 CSV에는 찍히지 않는 외부 물리 요인**(병의 초기 위치 1~2cm 오차, 박스 모서리 스침, 바닥 마찰)으로 넘어진 사례이며, 모션 궤적 수정만으로는 한계가 있고 **촉각·비전 센서 보완이 필요한 영역**임을 보여 줍니다.

### 3.2 성공과 실패를 따로 나눈 분리 군집 (`S0/S1` & `F0/F1`) 상세 해석

![실패 및 성공 내부 분리 클러스터링](figures/fig2_split_clustering.png)

통합 클러스터링(`J0/J1/J2`)이 전체 동작에서 *"치명적 결함이 있는가"*를 크게 갈랐다면, **분리 클러스터링**은 성공(17편)과 실패(26편)를 각각 따로 떼어 **"같은 성공인데 무엇이 다른가?"**, **"같은 실패인데 무엇이 다른가?"**를 정밀하게 해부합니다.

| 분리 군집 | 편수 | `Q2_Plus` 평균 (범위) | 통합 군집 구성 | 장면 A / B | 5축 평균 점수 (접근 / 운반K / 개방 / 파지 / 게이트) | 실무적 의미 |
|---|---:|---:|---|---:|---|---|
| **S0 (정석 성공)** | 10 | **85.4점** (75.8~93.6) | **`J0` 10편 (100%)** | 8 / 2 | `95.8 / 84.1 / 79.0 / 85.3 / 100.0` | 모방학습 최우선 **Gold Standard** 시연 데이터 |
| **S1 (보정 성공)** | 7 | **74.6점** (54.2~85.3) | `J0` 5 + `J1` 2 | 1 / 6 | `88.0 / 63.7 / 78.4 / 75.5 / 100.0` | 흔들림을 끝까지 만회한 **실전 보정** 데이터 |
| **F1 (미세·경계 실패)** | 16 | **60.3점** (33.9~84.1) | `J0` 12 + `J1` 4 | 8 / 8 | `78.5 / 59.6 / 67.9 / 79.8 / 77.2` | 단일 결함(9편) + 외부 미세접촉(7편) |
| **F0 (명확 결함 실패)** | 10 | **29.9점** (6.6~58.3) | **`J2` 6 + `J1` 4 (`J0` 0편)** | 1 / 9 | `71.9 / 29.7 / 41.2 / 40.2 / 43.7` | 제어·모션 수정으로 **즉시 제거 가능**한 구조적 실패 |

#### ① 성공(N=17) 내부: `S0` (정석 성공) vs `S1` (보정 성공)
- **`S0` — 정석 성공 (10편, 평균 85.4점)**  
  - **에피소드**: `EP21(93.6), EP36(92.2), EP07(89.3), EP12(88.4), EP33(87.9), EP06(85.6), EP24(84.1), EP09(79.2), EP03(77.5), EP04(75.8)`
  - **특징**: 10편 **전원이 `J0`**이며, 5개 축이 모두 79~100점으로 균형 잡혀 있습니다. 손바닥 기울기(`32.5°`)와 최대 닫힘(`0.67 rad`)도 적정 범위에 머물러, 어느 구간에서도 무리하지 않은 **교과서적 모범 동작**입니다.
  - **활용**: 향후 로봇 모방학습(Imitation Learning) 데이터를 선별할 때 **가장 먼저 넣어야 할 최상급(Gold Standard) 데이터**입니다.
- **`S1` — 보정 · 과닫힘 성공 (7편, 평균 74.6점)**  
  - **에피소드**: `EP27(85.3), EP31(81.5), EP15(80.6), EP30(77.3), EP52(73.8), EP49(69.7), EP48(54.2)`
  - **특징**: `S0`에 비해 **운반 수평 유지력 `K`가 20.4점 낮고(`63.7` vs `84.1`)**, 기울기(`38.8°`)와 닫힘(`0.75 rad`)이 더 큽니다. 그럼에도 **팔꿈치-손목 협응(`0.81`)을 높이고 개방 충격(`78.4점`, 조기이동 `100점`)을 차분히 제어해 결국 성공**해 낸 유형입니다.
  - **활용**: 결과는 성공이지만 특히 `EP48(54.2)·EP49(69.7)·EP52(73.8)`처럼 위험 요소가 섞여 있으므로, 모방학습 시 그대로 동등 가중치를 주기보다 **필터링하거나 낮은 가중치를 부여해야 할 데이터**입니다.

#### ② 실패(N=26) 내부: `F0` (명확 결함 실패) vs `F1` (미세 · 경계 실패)
- **`F0` — 명확 결함 실패 (10편, 평균 29.9점, Boot ARI 0.897 매우 안정)**  
  - **에피소드**: `EP14(58.3), EP45(43.9), EP25(39.1), EP46(31.0), EP40(30.7), EP50(27.5), EP34(25.9), EP55(18.5), EP53(17.6), EP51(6.6)`
  - **특징**: **`J2` 6편 전원 + `J1`의 심각한 4편**으로 구성되며 `J0`는 단 한 편도 없습니다. 운반 `K(29.7)`, 개방(`41.2`), 파지(`40.2`), 조기이동(`43.7`) 등 **2~4개 축이 동시에 무너진 구조적 실패**입니다.
  - **개선 방향**: 관절 제어기 수정(개방 후 대기 시간 추가, 손 닫힘 상한 제한, 운반 회전 상쇄)만으로 **가장 확실하고 빠르게 성공률을 끌어올릴 수 있는 1순위 개선(Actionable) 대상**입니다.
- **`F1` — 미세 · 경계 실패 (16편, 평균 60.3점)**  
  - **에피소드**: `[상위 7편 · 외부 미세접촉] EP11(84.1), EP22(84.1), EP42(84.0), EP19(83.0), EP18(76.8), EP29(69.5), EP26(65.8)` / `[하위 9편 · 단일 결함] EP47(52.1), EP23(50.0), EP41(49.8), EP16(49.7), EP37(48.1), EP35(47.7), EP13(44.9), EP17(41.8), EP38(33.9)`
  - **특징**: Scene A(8편)와 Scene B(8편)에 **정확히 반반 분포**합니다. 하위 9편은 전반적 궤적은 무난하나 **단일 치명 결함**(접근 과속 `EP35·38`, 조기 이동 `EP13·16·17·37`, 운반 K 붕괴 `EP23·41·47`) 한 가지로 넘어졌고, 상위 7편은 관절 로그상 성공과 거의 동일해 **외부 접촉·촉각 센서 보완이 필요한 영역**임을 분명히 보여 줍니다.

---

## 4. `Q2_Plus` 수행 품질 점수 상세 해석: 점수를 어떻게 읽을까?

### 4.1 수식의 직관적 구조

> **`Q2_Plus` = (기본 4개 단계의 안정성 가중합) × (조기 이동 페널티 게이트)**

- **기본 4개 단계 (합 100%)**: 접근 안정성(**20%**) + 운반 수평 유지력 `K`(**35%**) + 개방 병진·회전 안정성(**25%**) + 파지·협응(**20%**)
- **조기 이동 게이트 (`0.45 ~ 1.00`)**: 아무리 접근과 운반을 잘했더라도 **손이 열리기 전에 팔을 미리 빼버리면(치명적 실수) 전체 점수를 최대 절반 이상(×0.45) 깎는** 구조입니다. 이것이 단순 평균보다 훨씬 현실적인 이유입니다.
- **컨닝 없는 공정한 채점**: 0점과 100점의 기준선(`q05`, `q95`)은 **개발 데이터 35편에만 고정**해 두고, 테스트 8편은 한 번도 보지 않은 상태에서 그대로 채점했습니다.

### 4.2 점수 구간별 해석 및 Test 8 완벽 분리

![Q2_Plus 4구간 실패 위험도, Test 8 마진 및 대표 5사례 5축 분해](figures/fig6_q2_plus_zones_and_case_radar.png)

- **0 ~ 40점 (치명적 붕괴 구간 — 9편 중 9편, 100% 실패)**: `J2` 6편 전원과 복합 결함 실패들이 모입니다. 이 점수대가 나오면 동작 자체를 폐기하고 제어기를 점검해야 합니다.
- **40 ~ 65점 (결함 경고 구간 — 11편 중 10편, 91% 실패)**: 운반 붕괴(`J1`), 접근 과속, 조기 이동이 뚜렷하게 나타나는 위험 구간입니다. (유일한 성공은 아슬아슬한 `EP48 54.2점`)
- **65 ~ 80점 (경계 · 보정 구간 — 9편 중 3편, 33% 실패)**: 보정 성공(`S1`)과 미세 실패(`F1`)가 섞이는 구간입니다.
- **80 ~ 100점 (안정 · 정석 구간 — 14편 중 4편, 29% 실패)**: `S0` 정석 성공 대다수가 분포하는 모범 구간입니다.
- **Held-out Test 8편 완벽 분리 (그림 6-B)**: 처음 본 테스트 8편에서 **성공 4편(77.3~93.6점)**과 **실패 4편(33.9~65.8점)** 사이에 **+11.6점의 깨끗한 여유 마진(`AUC = 1.000`)**이 생겼습니다.

---

## 5. 실제 에피소드 5편으로 따라 읽는 진단 스토리 (그림 6-C)

1. **`EP21` — 정석 성공 (`S0`, Test 8, 93.6점)**: 5개 축이 모두 86~100점으로 빈틈이 없는 교과서적 수행입니다.
2. **`EP52` — 보정 성공 (`S1`, Dev 35, 기존 82.6점 → `Q2_Plus` 73.8점)**: 기존 점수는 접근 과속과 개방 회전 흔들림을 못 봐서 정석 성공급(82.6점)으로 과대평가했지만, `Q2_Plus`가 `접근 64점, 개방 58점`을 포착해 **'보정 성공'에 걸맞은 73.8점으로 합리적 교정**했습니다.
3. **`EP48` — 아슬아슬한 성공 (`J1 / S1`, Dev 35, 54.2점)**: 운반 수평 유지력(`K = 19점`)이 크게 흔들렸지만, 조기 이동이 없고(`100점`) 개방이 무난해(`67점`) 겨우 성공했습니다. 점수가 *"성공은 했지만 불안정했다"*는 사실을 정확히 경고합니다.
4. **`EP38` — 숨은 결함 실패 (`J0 / F1`, Test 8, 기존 41.1점 → `Q2_Plus` 33.9점)**: 군집에서는 `J0`에 들어갔지만, `Q2_Plus`가 `접근 과속 0점`과 `조기 이동 14점`을 동시에 잡아내어 33.9점(치명적 붕괴 구간)으로 정확히 분류했습니다.
5. **`EP51` — 최악 복합 실패 (`J2 / F0`, Dev 35, 6.6점)**: 접근 과속(`4점`), 운반 붕괴(`0점`), 파지 불안정(`28점`), 조기 이동(`0점`)이 한꺼번에 터진 최하위 실패 사례입니다.

---

## 6. 발표 Q&A 예상 질문 & 핵심 답변 4선

- **Q1. 점수가 84점인데 왜 실패(`EP11`, `EP42`)한 경우가 있나요?**  
  → *"관절 각도 로그만 보면 모범 동작과 거의 같기 때문입니다. 이는 모델 오류가 아니라, 관절 로그에 기록되지 않는 **외부 접촉·물체 초기 위치 오차**가 실패 원인임을 데이터로 분리해 낸 결과입니다."*
- **Q2. 성공인데 54점(`EP48`), 실패인데 66점(`EP26`)처럼 역전되는 사례는 문제가 아닌가요?**  
  → *"오히려 품질 점수가 제대로 작동한다는 증거입니다. `EP48`은 운반이 심하게 흔들렸지만 운 좋게 선 '거친 성공'이고, `EP26`은 전체 과정은 무난했으나 막판에 넘어진 '아까운 실패'입니다. 결과와 과정의 차이를 보여 주는 것이 품질 점수의 본래 목적입니다."*
- **Q3. 왜 분류기 확률(`P_success`)을 점수에 넣지 않았나요?**  
  → *"분류기 확률을 섞으면 분류기가 틀릴 때 점수도 같이 왜곡되고, '어느 동작이 나빴는지' 물리적 설명이 흐려집니다. 순수 물리 공식만으로도 Test 8 AUC 1.000, 전체 AUC 0.898을 달성했습니다."*
- **Q4. 이 분석으로 로봇을 개선한다면 무엇부터 고쳐야 하나요?**  
  → *"1순위는 **개방 완료 후 팔 이동 동기화(`J2` 6편 100% 실패 제거)**, 2순위는 **운반 중 손목-팔꿈치 협응 및 접근 속도 제한(`J1` 및 숨은 결함 14편 개선)**, 3순위는 **미세 접촉 실패 6편을 줄이기 위한 촉각/비전 피드백 도입**입니다."*
"""
    out_md.write_text(md, encoding="utf-8")


def write_interpretation_pdf(out_pdf: Path) -> None:
    reg, bold = register_fonts()
    st = make_styles(reg, bold)

    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=15 * mm,
        bottomMargin=15 * mm,
        title="Alice M1 Sim Clustering & Q2_Plus Friendly Interpretation Guide",
    )
    story = []

    # ── PAGE 1: Big Picture & Plain-Language Feature Dictionary ──
    story.append(Paragraph("Alice M1 Sim (Right Arm)  ·  별책 해설서", st["kicker"]))
    story.append(Paragraph("클러스터링 & 품질 점수(Q2_Plus) 친절한 해석 가이드", st["title"]))
    story.append(Paragraph("로봇이 왜 실패했는지, 같은 성공 안에서도 무엇이 다른지 쉽게 풀어 읽는 상세 해설", st["sub"]))

    story.append(
        callout_box(
            "<b>한눈에 보는 세 가지 분석의 차이 (시험 비유)</b><br/>"
            "• <b>분류 (F_QUIET)</b> = 합격 / 불합격 판정  →  <i>“병이 섰는가, 넘어졌는가?”</i><br/>"
            "• <b>클러스터링 (J0~J2 · S0~F0)</b> = 오답 유형 분류  →  <i>“어떤 종류의 실수(또는 동작 스타일)인가?”</i><br/>"
            "• <b>품질 점수 (Q2_Plus, 0~100점)</b> = 세부 채점표  →  <i>“성공·실패 안에서도 얼마나 깔끔하게 수행했는가?”</i>",
            st,
        )
    )
    story.append(Spacer(1, 4 * mm))

    story.append(Paragraph("1. 우리가 측정한 8가지 물리 신호를 쉬운 말로 풀면?", st["h1"]))
    story.append(
        Paragraph(
            "어려운 영어 변수명 대신, 실제 로봇 팔과 손가락이 어떻게 움직였는지를 일상어로 번역했습니다. "
            "모든 항목은 <b>로봇이 병을 부드럽고 안정적으로 다루는 방향</b>이 높은 점수가 되도록 통일했습니다.",
            st["body"],
        )
    )
    story.append(
        make_table(
            ["쉬운 이름", "실제 변수명", "로봇 동작에서의 의미", "좋은 방향"],
            [
                ["접근 안정성", "approach_speed_maxabs", "병을 잡으러 다가갈 때 너무 빠르게 들이받지 않는지", "느리고 차분할수록 ↑"],
                ["파지 적정성", "grasp_max_hand_closure", "손가락을 과하게 쥐어짜거나 헛잡지 않았는지", "과닫힘이 적을수록 ↑"],
                ["운반 수평 유지(K)", "rep_hold_cancel", "팔 관절 회전이 서로 상쇄되어 손바닥이 수평 유지되는지", "상쇄율이 높을수록 ↑"],
                ["팔꿈치-손목 협응(C)", "rep_hold_elbow_wrist", "운반 중 팔꿈치와 손목이 부드럽게 박자를 맞추는지", "협응이 높을수록 ↑"],
                ["개방 병진 충격(E)", "log_release_trans_energy", "손을 펼 때 손바닥이 옆/위아래로 휙 움직이지 않는지", "에너지가 작을수록 ↑"],
                ["개방 회전 충격(ω)", "novel_omega_place_maxabs", "병을 내려놓는 순간 손목이 확 비틀리지 않는지", "각속도가 작을수록 ↑"],
                ["조기 이동 게이트", "palm_motion_onset", "손가락이 병에서 다 떨어지기 전에 팔을 먼저 빼버렸는지", "다 편 뒤 움직여야 ↑"],
                ["(참고) 개방 기울기", "rep_rel_tilt_deg", "잡을 때보다 놓을 때 손바닥이 몇 도 기울어졌는지", "군집 프로파일 해석용"],
            ],
            [28 * mm, 41 * mm, 73 * mm, 32 * mm],
            st,
            hi=[0, 5, 6],
        )
    )

    # ── PAGE 2: Clustering Deep Interpretation ──
    story.append(PageBreak())
    story.append(Paragraph("2. 클러스터링 상세 해석: 로봇은 왜, 어떻게 실패하는가?", st["h1"]))
    story.append(scaled_image(FIG_DIR / "fig5_failure_hierarchy_and_j0_breakdown.png", max_w=174 * mm, max_h=68 * mm))
    story.append(Paragraph("그림 1. (A) 실패 원인의 3단 계층 구조 (J2 → J1 → J0)   (B) J0 내부 실패 12편의 5축 해부", st["cap"]))

    story.append(Paragraph("2.1 통합 군집(J2 → J1 → J0): 치명도 순서로 나뉜 3가지 동작 유형", st["h2"]))
    story.append(
        Paragraph(
            "• <b>J2 — 조기 이동 · 고충격 개방형 (6편, 성공 0%, 평균 21.2점)</b>: EP34·46·50·51·53·55 전원(100%)이 "
            "손가락이 다 펴지기도 전에 <b>평균 0.81초 먼저 팔을 움직였습니다</b>. 사람으로 치면 물병을 놓으며 손을 다 떼기 전에 "
            "팔을 확 치워 병을 쓰러뜨린 격이며, 6편 중 6편 모두 실패했습니다. 제어기 타이밍 수정으로 즉시 제거할 <b>1순위 결함</b>입니다.",
            st["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>J1 — 운반 불안정 · 과닫힘형 (10편, 성공 20%, 평균 51.3점)</b>: 조기 이동은 전혀 없지만(100점), "
            "병을 들고 이동할 때 <b>수평 유지력(K)이 무너지고 과닫힘</b>이 발생합니다. 같은 J1 안에서도 <b>EP48(54.2점)·EP49(69.7점)</b>은 "
            "마지막 내려놓기가 비교적 부드러워(67~74점) 간신히 버틴 <b>‘아슬아슬한 보정 성공(S1)’</b>입니다.",
            st["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>J0 — 정상 · 안정 동작형 (27편, 성공 55.6%, 평균 74.1점)</b>: 정석 성공(S0) 10편 전원이 여기 속하고 명확 결함 실패(F0)는 0편입니다. "
            "그런데 J0 안의 실패 12편을 <b>그림 1-B</b>로 해부해 보면 <b>정확히 반반(6편 vs 6편)</b>으로 갈립니다:<br/>"
            "&nbsp;&nbsp;① <b>숨은 단일 결함 6편</b>(EP38·17·13·35·37·16, 34~50점): 거시 패턴은 J0였지만 Q2_Plus가 <b>접근 과속(0점) 또는 조기 이동(14~50점)</b>을 정확히 포착.<br/>"
            "&nbsp;&nbsp;② <b>진짜 미세·경계 실패 6편</b>(EP29·18·19·42·22·11, 70~84점): 관절 움직임은 성공과 거의 같아, 로그에 안 찍히는 <b>외부 미세 접촉·초기 위치 오차</b>가 원인임을 역증명.",
            st["bullet"],
        )
    )
    story.append(Spacer(1, 2 * mm))

    # ── PAGE 3: Split Clustering Deep Interpretation (Dedicated Page!) ──
    story.append(PageBreak())
    story.append(Paragraph("3. 분리 군집 상세 해석: 같은 성공·실패 안에서도 무엇이 다른가?", st["h1"]))
    story.append(scaled_image(FIG_DIR / "fig2_split_clustering.png", max_w=174 * mm, max_h=60 * mm))
    story.append(Paragraph("그림 2. (좌) 실패 26편 내부 분리 (F0/F1, Boot ARI 0.897)   (우) 성공 17편 내부 분리 (S0/S1)", st["cap"]))

    story.append(
        make_table(
            ["분리 군집", "편수", "Q2_Plus 평균(범위)", "통합 구성", "A/B", "5축 평균 (접근/운반K/개방/파지/게이트)", "핵심 실무 의미"],
            [
                ["S0 정석 성공", "10", "85.4 (75.8~93.6)", "J0 100%", "8/2", "95.8 / 84.1 / 79.0 / 85.3 / 100", "모방학습 최우선 Gold Standard"],
                ["S1 보정 성공", "7", "74.6 (54.2~85.3)", "J0 5 · J1 2", "1/6", "88.0 / 63.7 / 78.4 / 75.5 / 100", "흔들림을 만회한 실전 보정 성공"],
                ["F1 미세·경계", "16", "60.3 (33.9~84.1)", "J0 12 · J1 4", "8/8", "78.5 / 59.6 / 67.9 / 79.8 / 77.2", "단일 결함(9) + 외부 미세접촉(7)"],
                ["F0 명확 결함", "10", "29.9 (6.6~58.3)", "J2 6 · J1 4", "1/9", "71.9 / 29.7 / 41.2 / 40.2 / 43.7", "제어 수정으로 즉시 제거 가능"],
            ],
            [24 * mm, 10 * mm, 26 * mm, 20 * mm, 10 * mm, 44 * mm, 40 * mm],
            st,
            hi=[0, 3],
        )
    )
    story.append(Spacer(1, 3 * mm))

    story.append(Paragraph("3.1 성공 내부 분리: S0 (정석 성공, 10편) vs S1 (보정 성공, 7편)", st["h2"]))
    story.append(
        Paragraph(
            "• <b>S0 정석 성공 (85.4점)</b> — EP21·36·07·12·33·06·24·09·03·04 (전원 J0). 5개 축 모두 79~100점으로 균형 잡혀 있고 "
            "기울기(32.5°)·닫힘(0.67 rad)이 적정하여, 향후 모방학습(Imitation Learning) 시 <b>최우선 학습 데이터</b>로 쓰기 적합합니다.",
            st["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>S1 보정 성공 (74.6점)</b> — EP27·31·15·30·52·49·48 (J0 5편 + J1 2편). S0보다 운반 수평 유지력(K)이 <b>20.4점 낮고</b> "
            "기울기(38.8°)·닫힘(0.75 rad)이 크지만, 높은 협응(0.81)과 차분한 개방(78.4점)으로 만회해 성공했습니다. "
            "EP48(54.2)·EP49(69.7)·EP52(73.8)처럼 위험이 섞인 성공은 학습 시 필터링·가중치 조절이 필요합니다.",
            st["bullet"],
        )
    )

    story.append(Paragraph("3.2 실패 내부 분리: F0 (명확 결함, 10편) vs F1 (미세·경계, 16편)", st["h2"]))
    story.append(
        Paragraph(
            "• <b>F0 명확 결함 실패 (29.9점, Boot ARI 0.897)</b> — EP14·45·25·46·40·50·34·55·53·51 (J2 6편 전원 + J1 4편, J0 0편). "
            "운반 K(29.7)·개방(41.2)·파지(40.2)·조기이동(43.7) 등 <b>2~4개 축이 동시에 붕괴</b>한 구조적 실패로, 모션·제어 수정만으로 즉시 줄일 수 있는 1순위 개선군입니다.",
            st["bullet"],
        )
    )
    story.append(
        Paragraph(
            "• <b>F1 미세·경계 실패 (60.3점)</b> — Scene A 8편 · B 8편으로 장면과 무관하게 발생합니다. "
            "하위 9편(EP38~EP47, 34~52점)은 전반적 궤적은 무난하나 <b>단일 결함(접근 과속·조기 이동·운반 K 붕괴)</b>으로 넘어졌고, "
            "상위 7편(EP26~EP11, 66~84점)은 관절 로그상 성공과 거의 동일해 <b>촉각·비전 센서 보완이 필요한 외부 접촉 실패</b>입니다.",
            st["bullet"],
        )
    )

    # ── PAGE 4: Quality Score Deep Interpretation & 5 Case Stories ──
    story.append(PageBreak())
    story.append(Paragraph("4. Q2_Plus 수행 품질 점수 상세 해석 및 5편 진단 스토리", st["h1"]))
    story.append(scaled_image(FIG_DIR / "fig6_q2_plus_zones_and_case_radar.png", max_w=174 * mm, max_h=72 * mm))
    story.append(Paragraph("그림 3. (A) 점수 4구간별 실패율  (B) Test 8편 +11.6점 안전 마진  (C) 대표 5사례 5축 세부 진단", st["cap"]))

    story.append(Paragraph("4.1 점수 구간별 해석 가이드 (어느 점수부터 위험한가?)", st["h2"]))
    story.append(
        make_table(
            ["점수 구간", "성공 / 실패", "실패율", "현장에서 읽는 의미"],
            [
                ["0 ~ 40점 (치명적 붕괴)", "0 / 9", "100%", "J2 6편 전원 + 복합 결함. 즉시 제어기 수정이 필요한 완전 실패 구간"],
                ["40 ~ 65점 (결함 경고)", "1 / 10", "91%", "운반 붕괴(J1)·접근 과속·조기 이동 발생. 사실상 실패 위험군 (유일 성공 EP48)"],
                ["65 ~ 80점 (경계 · 보정)", "6 / 3", "33%", "보정 성공(S1)과 미세 실패(F1)가 교차하는 아슬아슬한 수행 구간"],
                ["80 ~ 100점 (안정 · 정석)", "10 / 4", "29%", "정석 성공(S0) 대다수 분포. 관절 운동학 기준 모범 수행 구간"],
            ],
            [38 * mm, 20 * mm, 16 * mm, 100 * mm],
            st,
            hi=[0, 1],
        )
    )
    story.append(Spacer(1, 3 * mm))

    story.append(Paragraph("4.2 대표 에피소드 5편으로 따라 읽는 진단 스토리 (그림 3-C)", st["h2"]))
    story.append(Paragraph("• <b>EP21 (93.6점 · Test 8 정석 성공 S0)</b>: 5개 축 모두 86~100점으로 빈틈이 없는 교과서적 모범 동작.", st["bullet"]))
    story.append(Paragraph("• <b>EP52 (82.6→73.8점 · 보정 성공 S1)</b>: 기존 Q2는 접근 과속·개방 회전을 놓쳐 82.6점으로 과대평가했으나, Q2_Plus가 이를 반영해 ‘보정 성공’에 걸맞은 73.8점으로 합리적 교정.", st["bullet"]))
    story.append(Paragraph("• <b>EP48 (54.2점 · 아슬아슬 성공 J1/S1)</b>: 운반 수평 유지(19점)가 크게 흔들렸으나 마지막 개방이 무난해 겨우 성공. “성공했지만 위험했다”는 경고 기능 입증.", st["bullet"]))
    story.append(Paragraph("• <b>EP38 (41.1→33.9점 · Test 8 숨은 결함 실패)</b>: 군집은 J0였지만 Q2_Plus가 접근 과속(0점)+조기 이동(14점)을 동시 포착해 치명적 붕괴 구간으로 정확히 판별.", st["bullet"]))
    story.append(Paragraph("• <b>EP51 (6.6점 · 최악 복합 실패 J2/F0)</b>: 접근(4점)·운반(0점)·파지(28점)·조기이동(0점)이 모두 무너진 최하위 사례.", st["bullet"]))

    # ── PAGE 5: Q&A Defense & Actionable Roadmap ──
    story.append(PageBreak())
    story.append(Paragraph("5. 발표 Q&A 예상 질문 & 모범 답변 4선", st["h1"]))

    qas = [
        (
            "Q1. 점수가 84점인데 왜 실패(EP11, EP42)한 경우가 있나요?",
            "관절 각도 로그만 보면 모범 동작과 거의 같기 때문입니다. 이는 점수 오류가 아니라, 관절 로그에 기록되지 않는 <b>외부 미세 접촉·초기 위치 편차</b>가 실패 원인임을 데이터로 분리해 낸 결과입니다.",
        ),
        (
            "Q2. 성공인데 54점(EP48), 실패인데 66점(EP26)처럼 점수가 겹치는 구간은 괜찮나요?",
            "오히려 품질 점수가 본래 목적대로 작동한다는 증거입니다. EP48은 운반이 심하게 흔들렸지만 운 좋게 선 ‘거친 성공’이고, EP26은 과정은 무난했으나 막판에 넘어진 ‘아까운 실패’입니다. 결과(성패)와 과정의 질을 구분해 주는 것이 점수의 핵심 가치입니다.",
        ),
        (
            "Q3. 왜 분류기 확률(P_success)을 점수 공식에 섞지 않았나요?",
            "분류기 확률을 넣으면 분류기가 오판할 때 점수도 함께 왜곡되고, 어느 동작이 나빴는지 물리적 설명력이 흐려집니다. 순수 물리 공식만으로도 Dev-35 고정 기준에서 <b>Held-out Test 8 AUC 1.000(+11.6점 마진)</b>과 전체 AUC 0.898을 달성했습니다.",
        ),
        (
            "Q4. 이 분석 결과로 Alice M1 로봇을 실제 개선한다면 무엇부터 고쳐야 하나요?",
            "<b>1순위</b>는 손가락 개방 완료 후 팔 이동 동기화(J2 6편 100% 실패 즉시 제거), <b>2순위</b>는 접근 속도 상한 설정 및 운반 중 팔꿈치-손목 협응 개선(J1 및 숨은 결함 14편 개선), <b>3순위</b>는 관절 로그로 구분 안 되는 미세 접촉 실패 6편을 줄이기 위한 촉각·비전 피드백 도입입니다.",
        ),
    ]
    for q, a in qas:
        story.append(callout_box(f"<b>{q}</b><br/>→ {a}", st, warm=False))
        story.append(Spacer(1, 3.5 * mm))

    story.append(Spacer(1, 2 * mm))
    story.append(
        callout_box(
            "<b>발표 마무리 한 문장 요약</b><br/>"
            "“분류기는 <b>성공/실패</b>를 맞히고, 2단 클러스터링은 <b>왜 실패했는지(조기이동 vs 운반붕괴 vs 미세접촉)</b>를 진단하며, "
            "Q2_Plus 점수는 <b>같은 결과 안에서도 얼마나 안정적이었는지(93.6점 정석 성공 vs 54.2점 아슬아슬한 성공)</b>를 0~100점으로 채점합니다.”",
            st,
            warm=True,
        )
    )

    doc.build(story)


def main() -> None:
    write_interpretation_md(PKG_DIR / "Alice_M1_Sim_Interpretation_Guide.md")
    write_interpretation_pdf(PKG_DIR / "Alice_M1_Sim_Interpretation_Guide.pdf")

    # Append guide mention to README.md
    readme = PKG_DIR / "README.md"
    txt = readme.read_text(encoding="utf-8")
    if "Alice_M1_Sim_Interpretation_Guide.pdf" not in txt:
        txt = txt.replace(
            "├── Alice_M1_Sim_Final_Report.pdf",
            "├── Alice_M1_Sim_Interpretation_Guide.md           # 클러스터링·점수 친절한 상세 해석 가이드 (Markdown)\n"
            "├── Alice_M1_Sim_Interpretation_Guide.pdf          # 클러스터링·점수 친절한 상세 해석 가이드 (4쪽 PDF)\n"
            "├── Alice_M1_Sim_Final_Report.pdf",
        )
        readme.write_text(txt, encoding="utf-8")

    # Rebuild ZIP archive
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(PKG_DIR.rglob("*")):
            if fp.is_file():
                zf.write(fp, f"{PKG_DIR.name}/{fp.relative_to(PKG_DIR).as_posix()}")

    print(f"Created standalone interpretation guide (MD + PDF) inside {PKG_DIR}")
    print(f"Updated ZIP archive: {ZIP_PATH} ({ZIP_PATH.stat().st_size / 1024:.1f} KB)")
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        print(f"Total files in ZIP: {len(zf.namelist())}")


if __name__ == "__main__":
    main()
