# Strict5 선별 과정 보고서

작성: 2026-12-01 (Asia/Seoul)  
실행 스크립트: `ml/select_strict_feature_shortlist.py`  
산출물: `STRICT_SHORTLIST.json`, `strict_gate_diagnostics.csv`, `strict_survivors_g1g5.csv`, `strict_shortlist_report.md`  
후속 민감도: `ml/outputs/strict5_split_stress/STRICT5_SPLIT_STRESS_REPORT.md`

---

## 0. Strict5가 무엇인가

**Strict5**는 기존(existing) + novel 물리 피처 풀 **389개**에 대해, explore-only 다중 게이트(STRICT 티어)를 모두 통과한 **5개 피처 숏리스트**다.

| # | Feature | Source | Mechanism |
| ---: | --- | --- | --- |
| 1 | `approach_track_err_std` | existing | approach_stability |
| 2 | `novel_finger_sync_at_grasplift_mean` | novel | grasp_closure |
| 3 | `novel_lift_closure_slope` | novel | lift_grip_slip |
| 4 | `novel_post_release_omega_max` | novel | retreat_yank |
| 5 | `carry_right_vy_mean` | existing | transport_lateral |

모델 관례: LogReg L2 + `class_weight=balanced` + StandardScaler. **계수(`C`)만** train/explore에서 튜닝하고, 피처 목록은 게이트로 고정한다.

---

## 1. 왜 다시 선별했는가 (선행 맥락)

1. **원 전역 top-|d| 선별**은 동일 48개에서 피처를 고르고 같은 데이터로 점수를 매겨 **~94% Acc 과신(selection leakage)** 이 있었다.
2. **Locked5** (`LOCKED_FEATURES.json`)는 leakage-safe 프로토콜용으로 동결된 k=5다. confirm에서 재랭킹하지 않는다.  
   - `approach_track_err_std`, `approach_speed_maxabs`, `lift_closure_std`, `carry_right_vy_mean`, `prop_retreat_burst_speed`
3. Novel 물리 피처(90)가 추가된 뒤 **풀 뱅크 389**에서 “효과 + 우연 아님 + 안정 + 기구학 해석”을 동시에 만족하는 후보만 남기기 위해 **strict multi-gate**를 돌렸다.
4. Strict5는 locked5를 **대체하는 운영 동결본이 아니라**, 게이트를 통과한 **대체/보강 후보 숏리스트**다. 권장 운영 후보는 오히려 locked5를 유지하고 novel 3개만 붙인 **plus3** (`LOCKED_PLUS_STRICT3.json`)였다. Strict5는 그 게이트의 **STRICT 통과 집합 그 자체**다.

---

## 2. 데이터·분할 규칙

| 항목 | 값 |
| --- | --- |
| Episodes | N=48 (success 27 / fail 21) |
| Feature pool | existing 299 + novel 90 = **389** |
| Explore / confirm | **31 / 17** (층화, `explore_confirm_split.csv`) |
| 게이트 통계 | **explore only** |
| Confirm 역할 | 최종 숏리스트 **1회 평가만** (재랭킹·재선별 금지) |
| Soft leakage | 피처 가설·풀이 이 48개 분석 이력에 뿌리둠 → 외부 신규 배치가 진짜 확정 시험 |

```text
augmented_feature_cache.csv  ──┐
novel_physics_features.csv   ──┼──► pool 389
explore_confirm_split.csv    ──┘
        │
        ▼
 select_strict_feature_shortlist.py
   G1 coverage → G2 effect → G3 FDR → G4 stability → G5 physics
        │
        ▼  STRICT survivors (5)
   G6 non-redundant prune (+ mechanism cap)
        │
        ▼
 STRICT_SHORTLIST (Strict5)
        │
        ├─ confirm Acc (once) / LOO / repeated holdout
        └─ later: split-size · character stress (별도 보고서)
```

---

## 3. 게이트 정의 (STRICT 통과 조건)

모든 STRICT 피처는 아래를 **동시에** 만족해야 한다.

| Gate | 이름 | 규칙 | 목적 |
| --- | --- | --- | --- |
| **G1** | Coverage | explore에서 finite ≥80%, non-constant | 깨진/상수 피처 제거 |
| **G2** | Effect | explore \|Cohen's d\| ≥ **0.55** | 최소 효과 크기 |
| **G3** | Not chance | label permutation (2000회) → BH-FDR **q≤0.10** within **physics-ok family** | 다중검정 하 “우연” 억제 |
| **G4** | Stability | bootstrap 선택 빈도 ≥ **0.35** (80×, corr-prune top-10) | 표본 흔들림에 안 사라짐 |
| **G5** | Physics | tip-over / grasp–place **mechanism allowlist** | 해석 가능한 기구만 |
| **G6** | Non-redundant | greedy \|r\|\<0.70; vs locked \|r\|\<0.80; 기구당 ≤2; mean/rms 클론 제거 | 중복·과대 가설공간 축소 |

### 3.1 G3 FDR family (중요)

- **Primary:** label-blind으로 미리 고른 **physics-ok ∩ G1** 가족(약 149가설) 안에서만 BH-FDR.
- **Diagnostic:** 풀 389에 FDR → 이 N에서는 **0 pass**(기대한 가혹함). “풀 FDR 통과”를 STRICT 조건으로 쓰지 않는다.
- STRONG 티어(폴백): FDR **또는** raw p≤0.01 + stab≥0.25. 이번 실행에서는 STRICT가 비어 있지 않아 **STRICT만 사용**.

### 3.2 G4 bootstrap가 하는 일

전체 48에서 층화 65% 리샘플을 80번 뽑고, 각 리샘플에서 physics-ok 피처의 \|d\|≥0.55 후보를 상관 prune 후 top-10에 들어가면 카운트한다. 빈도 ≥0.35면 안정으로 본다.

### 3.3 G5 mechanism allowlist (발췌)

허용 예: approach_stability, grasp_closure, lift_grip_slip, transport_lateral, retreat_yank, place_tilt/impact, …  
거부 예: `n_*` 카운트, duration, 매핑 안 된 generic phase/prop/cand, 깨진 bookkeeping.

### 3.4 G6 prune 세부

1. Survivor끼리 explore 상관 \|r\|≥0.70이면 \|d\|·stability 점수 높은 쪽만 유지.  
2. Locked와 \|r\|≥0.80이면(본인이 locked가 아니면) 탈락.  
3. 같은 mechanism ≤2개.  
4. 명시 클론 규칙: finger_sync mean/std vs at_grasplift, omega mean vs max, `carry_right_dy` vs `carry_right_vy_mean` 등.

---

## 4. 퍼널 결과 (이번 실행)

| Stage | n |
| --- | ---: |
| Pool | 389 |
| Physics-ok (G5 allow) | 149 |
| Effect \|d\|≥0.55 (G2) | 125 |
| FDR q≤0.10 physics family (G3) | 9 |
| Full-pool FDR q≤0.10 (diag) | 0 |
| STRICT = G1∧G2∧G3∧G4∧G5 | **5** |
| After G6 shortlist | **5** (추가 탈락 없음) |

G3까지 9개가 남았고, 그중 안정성·물리까지 겹친 **5개만** STRICT. G6에서 더 줄이지 않았다 → Strict5 = STRICT 통과 집합.

### 4.1 Strict5 게이트 수치

| Feature | \|d\|exp | perm p | FDR q | stab | univ LOO | locked? |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `approach_track_err_std` | 1.15 | 0.0035 | 0.083 | 0.975 | 0.69 | yes |
| `novel_finger_sync_at_grasplift_mean` | 1.33 | 0.0020 | 0.074 | 0.838 | 0.77 | no |
| `novel_lift_closure_slope` | 1.07 | 0.0030 | 0.083 | 0.800 | 0.71 | no |
| `novel_post_release_omega_max` | 1.24 | 0.0005 | 0.074 | 0.762 | 0.71 | no |
| `carry_right_vy_mean` | 1.49 | 0.0010 | 0.074 | 0.712 | 0.75 | yes |

### 4.2 물리 해석 (선별 이유의 한 줄)

1. Approach palm wobble → 접촉/넘어짐 위험  
2. Grasp/lift 순간 finger asynchrony → 불안정 그립  
3. Lift 중 closure drift → slip  
4. Release 후 residual ω → yank / tip impulse  
5. Lateral carry velocity → place 모멘텀 / tip torque  

### 4.3 Near-miss (탈락 이유)

안정·효과는 있으나 **FDR q≤0.10 실패**:

| Feature | \|d\| | p | q | stab |
| --- | ---: | ---: | ---: | ---: |
| `novel_palm_roll_place_std` | 0.94 | 0.013 | 0.107 | 0.55 |
| `carry_right_vz_mean` | 0.85 | 0.014 | 0.107 | 0.53 |
| `novel_finger_sync_std` | 0.78 | 0.036 | 0.158 | 0.46 |

Locked5 중 STRICT를 **재통과하지 못한** 항목(동결 유지용으로만 남김):  
`approach_speed_maxabs` (q≈0.15, stab≈0.33), `lift_closure_std` (q≈0.15, stab≈0.30), `prop_retreat_burst_speed` (q≈0.11, stab≈0.14).

---

## 5. 선별 직후 1회 평가 (confirm 재랭킹 없음)

Explore에서 `C`만 튜닝 → confirm 1회.

| Set | confirm Acc | LOO | rep mean |
| --- | ---: | ---: | ---: |
| locked5 frozen | 0.765 | 0.896 | 0.882 |
| **strict shortlist (Strict5)** | **0.706** | 0.875 | 0.899 |
| locked5 + 3 strict novel (plus3) | **0.941** | 0.875 | 0.906 |

해석:

- Strict5 confirm **0.706**은 locked5(0.765)보다 낮다. “게이트 통과 = confirm 최고점”이 아니다.
- Plus3(locked5 유지 + novel 3)이 이 분할에서 점수는 높지만, **confirm을 본 뒤 조합을 고른 soft peek 위험**이 있어 외부 배치 전제 없이는 일반화 주장에 쓰지 않는다.
- 프로토콜 권고: locked5 **unfreeze 금지**; novel 3은 **사전등록 add-on**으로만.

---

## 6. Locked5 · Strict5 · Plus3 관계

```text
Locked5  ──(동결 운영 베이스)──► leakage-safe confirm claims
   │
   │  겹침: approach_track_err_std, carry_right_vy_mean
   │
Strict5 ──(STRICT 게이트 통과 5)──► 대체 숏리스트 / 민감도 분석 대상
   │
   └─ novel 3개 ──► Plus3 = Locked5 ∪ {finger_sync, lift_slope, post_ω}
```

| | Locked5 | Strict5 | Plus3 |
| --- | --- | --- | --- |
| 크기 | 5 | 5 | 8 |
| 선별 | 역사적 동결 | G1–G6 STRICT | locked5 + strict novel3 |
| confirm (동일 split) | 0.765 | 0.706 | 0.941 |
| 역할 | primary protocol | gate-honest shortlist | candidate add-on |

---

## 7. 선별 이후 검증과의 연결 (스트레스 상세)

Strict5를 **고정**한 채 돌린 분할 스트레스 요약. 전문·전표는 `ml/outputs/strict5_split_stress/STRICT5_SPLIT_STRESS_REPORT.md`.

### 7.1 크기 (층화 랜덤 80회)

| n_test | Acc mean±std | q05 | median | min |
| ---: | ---: | ---: | ---: | ---: |
| 4 | 0.897±0.172 | 0.500 | 1.000 | 0.250 |
| 8 | 0.897±0.110 | 0.750 | 0.875 | 0.750 |
| 12 | 0.886±0.091 | 0.746 | 0.917 | 0.667 |
| 16 | 0.884±0.080 | 0.750 | 0.875 | 0.625 |
| 24 | 0.871±0.058 | 0.792 | 0.875 | 0.708 |

기댓값은 안정, **작은 n의 하한(q05/min)만 크게 출렁임**.

### 7.2 특성별 Acc mean (대표)

| 프로토콜 | 설정 | Acc mean | q05 / min | 메모 |
| --- | --- | ---: | ---: | --- |
| their_fixed_test8 | n=8 | 1.000 | 1.00 / 1.00 | 1회 |
| easy_test | n=8/12/16 | 0.938 / 0.919 / 0.920 | ≥0.83 | 확신 높은 샘플 |
| fail/succ_heavy | n=8–16 | 0.87–0.91 | q05≈0.74 | 비율엔 강함 |
| hard_test | n=12 | 0.825 | 0.67 / 0.67 | 경계 샘플 |
| late/early order | n=8–24 | 0.79–0.94 | — | early n=24=0.792; late fail-rec 낮음 |
| KMeans holdout | k=3/4/5 | 0.838 / 0.850 / 0.835 | 최악 **0.556** | 군집별 편차 큼 |
| adversarial | n=8/12/16 | **0.775 / 0.740 / 0.734** | q05 0.50–0.62 | L2≈1.8–2.0 |
| noise σ=1.0 | n=8/16 | 0.794 / 0.775 | q05 0.625 | |
| noise σ=1.5 | n=8/16 | **0.719 / 0.730** | q05 ≈0.50–0.56 | |

### 7.3 해석

선별 게이트가 “우연·불안정·비물리”를 걸러 낸 뒤에도 **분포 이동·노이즈**에서는 점수가 내려간다. Strict5는 explore 게이트를 통과한 해석 가능 숏리스트이지, 모든 분할에서 고Acc를 보장하지 않는다. 보고 시에는 층화 n≥12 mean±std/q05와 함께 adversarial·KMeans 바닥을 같이 적을 것.

---

## 8. 재현 방법

```bash
# 1) 게이트 선별 (explore-only)
python ml/select_strict_feature_shortlist.py

# 2) (선택) locked5 + strict novel3 검증 — 피처 재선별 없음
python ml/validate_locked_plus_strict3.py

# 3) Strict5 고정 후 분할 스트레스
python ml/scripts/strict5_split_stress.py
```

---

## 9. 한줄 결론

Strict5는 **389 → physics 149 → effect 125 → FDR 9 → STRICT 5** 퍼널에서, explore-only로 **효과·FDR·안정·물리·비중복**을 모두 통과한 다섯 피처다. Confirm 점수는 0.706으로 화려하지 않지만, 선별 규칙이 투명하고 이후 스트레스에서 **랜덤 분할 ~0.87–0.90 / 가혹 분할 ~0.73** 수준의 거동을 보인다. 운영 claim은 여전히 **locked5(또는 사전등록 plus3) + 외부 에피소드** 기준을 따른다.
