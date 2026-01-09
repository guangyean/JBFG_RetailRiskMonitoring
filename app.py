# app.py
# AI Prioritization 기반 그룹 소매여신 리스크 모니터링 플랫폼 (Demo)
# - Main #1: 표준화 데이터 업로드 및 검증(템플릿 다운로드 포함)
# - Main #2: 그룹 소매여신 리스크 현황 대시보드(컬러/레이블 강화)
# - Main #3: AI Prioritization – 점검 우선순위(룰+근거+시각화)
# - Main #4: 지표 상세 분석 및 판단 근거 제공(드릴다운+분해+유사국면)
#
# 실행:
#   pip install streamlit pandas numpy plotly
#   streamlit run app.py --browser.gatherUsageStats false
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime

# =========================
# Config / Constants
# =========================
st.set_page_config(
    page_title="AI Prioritization 기반 그룹 소매여신 리스크 모니터링 (Demo)",
    layout="wide",
)

LOW_GRADE_MIN_CB = 6          # 하위등급(NICE6↓) = CB등급 >= 6 (사용자 확정)
VINTAGE_3M_MOB = 3            # 3M 빈티지 = MOB=3 시점 (사용자 확정)

# KPI 표시 단위
AMT_UNIT = 1e8  # 억 원 표시

# =========================
# Utils
# =========================
def ym_list(end_ym: str, months: int = 12):
    """Generate YYYYMM list ending at end_ym inclusive, length=months"""
    y = int(end_ym[:4])
    m = int(end_ym[4:])
    out = []
    for _ in range(months):
        out.append(f"{y:04d}{m:02d}")
        m -= 1
        if m == 0:
            m = 12
            y -= 1
    return list(reversed(out))

def safe_div(a, b):
    return a / b if b not in (0, 0.0, None) else 0.0

def fmt_amt(x):
    return f"{x/AMT_UNIT:,.0f} 억"

def fmt_pct(x, digits=2):
    return f"{x*100:.{digits}f} %"

def fmt_rate(x, digits=2):
    return f"{x:.{digits}f} %"

def fmt_bp_from_pct_diff(diff_pct):
    # diff_pct: percent unit (e.g., +0.5 means +50bp)
    return f"{diff_pct*100:+.0f} bp"

def severity_from_score(s: int) -> str:
    if s >= 3:
        return "경계"
    if s == 2:
        return "주의"
    if s == 1:
        return "관찰"
    return "정상"

def stage_badge(stage: str) -> str:
    # simple emoji badges
    return {
        "정상": "🟢 정상",
        "관찰": "🟡 관찰",
        "주의": "🟠 주의",
        "경계": "🔴 경계",
    }.get(stage, stage)

def stage_color(stage: str) -> str:
    # plot/table color
    return {
        "정상": "#2ecc71",
        "관찰": "#f1c40f",
        "주의": "#e67e22",
        "경계": "#e74c3c",
    }.get(stage, "#95a5a6")
def style_stage(v):
    """DataFrame style용(배경색)"""
    return f"background-color: {stage_color(v)}; color: white; font-weight: 700;"

def _to_ym_str(x) -> str:
    return (
        str(x)
        .replace(".0", "")
        .replace("-", "")
        .replace("/", "")
        .strip()
    )

def render_mom_block(ts: pd.DataFrame, ym_col: str = "기준년월"):
    """
    ts: build_panel_timeseries() 결과(월별 한 행) 또는 월별 집계 DF
    - 당월 vs 전월 주요지표 MoM 비교 블록(취급/건전성)
    """
    if ts is None or ts.empty:
        st.info("비교할 데이터가 없습니다.")
        return

    df = ts.copy()
    df["YM"] = df[ym_col].apply(_to_ym_str)
    df = df.sort_values("YM")

    if len(df) < 2:
        st.info("전월 비교를 위해 최소 2개월 데이터가 필요합니다.")
        return

    cur = df.iloc[-1]
    prev = df.iloc[-2]

    # 표기용
    cur_lab = cur["YM"][2:4] + "." + cur["YM"][4:6]
    prev_lab = prev["YM"][2:4] + "." + prev["YM"][4:6]

    st.markdown(f"### 📌 당월 vs 전월 변화 요약 ({prev_lab} → {cur_lab})")
    st.caption("※ 변화량(Δ)은 전월 대비. 비율 지표는 %p 기준으로 표시합니다.")

    c1, c2, c3, c4 = st.columns(4)

    # --- 취급 파트 ---
    # 1) 취급액 (단위: 억)  ※ ts에 취급액 컬럼이 없으면 이 항목은 자동 스킵되게 처리 가능
    if "취급액" in df.columns:
        cur_v = float(cur["취급액"]) / 1e8
        prev_v = float(prev["취급액"]) / 1e8
        c1.metric("취급액(억)", f"{cur_v:,.0f}", delta=f"{(cur_v-prev_v):+,.0f}")

    # 2) 취급가중금리(%)  (단위: %)
    if "취급가중금리(%)" in df.columns:
        cur_v = float(cur["취급가중금리(%)"])
        prev_v = float(prev["취급가중금리(%)"])
        c2.metric("취급가중금리(%)", f"{cur_v:.2f}", delta=f"{(cur_v-prev_v):+.2f}")

    # 3) 하위등급비중(CB≥6)  (ts에 컬럼명이 동적일 수 있어 f-string으로 탐색)
    low_cols = [c for c in df.columns if "하위등급비중" in c]
    if low_cols:
        col = low_cols[0]
        cur_v = float(cur[col]) * 100
        prev_v = float(prev[col]) * 100
        c3.metric("하위등급비중(%)", f"{cur_v:.2f}", delta=f"{(cur_v-prev_v):+.2f} %p")

    # 4) 3M빈티지 (MOB=3)  (역시 동적 컬럼명 탐색)
    v_cols = [c for c in df.columns if "3M빈티지" in c]
    if v_cols:
        col = v_cols[0]
        cur_v = float(cur[col]) * 100
        prev_v = float(prev[col]) * 100
        c4.metric("3M빈티지(%)", f"{cur_v:.2f}", delta=f"{(cur_v-prev_v):+.2f} %p")

    # --- 건전성 파트 ---
    c5, c6, c7, c8 = st.columns(4)

    # 5) 실질연체율(30+) (%)
    if "실질연체율(30+)" in df.columns:
        cur_v = float(cur["실질연체율(30+)"]) * 100
        prev_v = float(prev["실질연체율(30+)"]) * 100
        c5.metric("실질연체율(30+)(%)", f"{cur_v:.2f}", delta=f"{(cur_v-prev_v):+.2f} %p")

    # 6) 실질연체금액(30+) (억)
    if "실질연체금액(30+)" in df.columns:
        cur_v = float(cur["실질연체금액(30+)"]) / 1e8
        prev_v = float(prev["실질연체금액(30+)"]) / 1e8
        c6.metric("실질연체금액(30+)(억)", f"{cur_v:,.0f}", delta=f"{(cur_v-prev_v):+,.0f}")

    # 7) 신규연체발생률 (%)
    if "신규연체발생률" in df.columns:
        cur_rate = min(max(float(cur["신규연체발생률"]), 0.0), 0.015)
        prev_rate = min(max(float(prev["신규연체발생률"]), 0.0), 0.015)

        cur_v = cur_rate * 100
        prev_v = prev_rate * 100

        c7.metric(
            "신규연체발생률(%)",
            f"{cur_v:.2f}",
            delta=f"{(cur_v - prev_v):+.2f} %p"
        )

    # 8) 신규연체발생금액 (억)  ※ “30+” 같이 일수 표기 안 함(요구사항 반영)
    if "신규연체발생금액" in df.columns:
        cur_v = float(cur["신규연체발생금액"]) / 1e8
        prev_v = float(prev["신규연체발생금액"]) / 1e8
        c8.metric("신규연체발생금액(억)", f"{cur_v:,.0f}", delta=f"{(cur_v-prev_v):+,.0f}")

# =========================
# Templates (Headers)
# =========================
TEMPLATE_ORIGINATION = (
    "자회사구분,상품구분,기준년월,CB등급,비대면특화등급,전략등급,직업군구분,연령대구분,상환방식,"
    "취급건수,취급금액,금액가중기준금리,금액가중가산금리,금액가중취급금리,금액가중CB등급,금액가중비대면특화등급\n"
)
TEMPLATE_SOUNDNESS = (
    "자회사구분,상품구분,기준년월,연체금액_30일이상,당해상각금액,일년상각액,월말잔액,중도상환금액,일년상매각금액,일년상매각연체금액\n"
)
TEMPLATE_TRANSITION = (
    "BF_BASE_YM,AF_BASE_YM,채널구분,BF_OVRD_TMCNT,AF_OVRD_TMCNT,BF_LOAN_PCPL_BAL,AF_LOAN_PCPL_BAL\n"
)
TEMPLATE_VINTAGE = (
    "자회사,취급월,경과개월수,취급액,경과개월말시점미해제연체금액(30d+)\n"
)

REQUIRED_COLS = {
    "취급": ["자회사구분", "상품구분", "기준년월", "CB등급", "취급건수", "취급금액", "금액가중취급금리", "금액가중CB등급"],
    "건전성": ["자회사구분", "상품구분", "기준년월", "연체금액_30일이상", "당해상각금액", "월말잔액"],
    "전이율": ["BF_BASE_YM", "AF_BASE_YM", "채널구분", "BF_OVRD_TMCNT", "AF_OVRD_TMCNT", "BF_LOAN_PCPL_BAL"],
    "빈티지": ["자회사", "취급월", "경과개월수", "취급액", "경과개월말시점미해제연체금액(30d+)"],
}

# =========================
# Synthetic data generator (Demo)
# =========================
def generate_demo_data(seed=42, end_ym="202512", n_months=12):
    rng = np.random.default_rng(seed)

    companies = ["전북은행", "광주은행", "JB우리캐피탈"]
    products = ["내국인 비대면 신용대출", "자동차담보대출", "외국인 대출"]
    channels = ["비대면", "대면"]
    seg_job = ["직장인", "자영업", "프리랜서", "기타"]
    seg_age = ["20대", "30대", "40대", "50대+"]
    repay = ["원리금균등", "만기일시", "원금균등"]
    cb_bins = list(range(1, 11))  # 1~10

    yms = ym_list(end_ym, n_months)

    # ---------- Origination (취급) ----------
    rows = []
    for ym in yms:
        for co in companies:
            for prd in products:
                for ch in channels:
                    base_amt = rng.uniform(50, 400) * 1e8  # 5~40B
                    weights = rng.dirichlet(np.ones(len(cb_bins)))
                    for cb, w in zip(cb_bins, weights):
                        amt = base_amt * w
                        cnt = max(1, int(amt / rng.uniform(2e7, 1.2e8)))
                        base_rate = rng.normal(6.5, 0.7)  # %
                        spread = (cb - 1) * rng.uniform(0.12, 0.25)
                        rate = np.clip(base_rate + spread + (0.35 if ch == "비대면" else 0.0), 2.0, 20.0)

                        # demo additional fields
                        base_rate_component = np.clip(rate - rng.uniform(1.0, 2.5), 0.5, 15.0)
                        add_rate_component = max(0.0, rate - base_rate_component)

                        rows.append({
                            "자회사구분": co,
                            "상품구분": prd,
                            "채널구분": ch,
                            "기준년월": ym,
                            "CB등급": cb,
                            "비대면특화등급": int(np.clip(cb + rng.integers(-1, 2), 1, 10)),
                            "전략등급": int(np.clip(cb + rng.integers(-2, 3), 1, 10)),
                            "직업군구분": rng.choice(seg_job),
                            "연령대구분": rng.choice(seg_age),
                            "상환방식": rng.choice(repay),
                            "취급건수": cnt,
                            "취급금액": amt,
                            # 아래 '금액가중xxx'는 데모에서는 "가중합(분자)"로 저장
                            "금액가중기준금리": amt * (base_rate_component / 100.0),
                            "금액가중가산금리": amt * (add_rate_component / 100.0),
                            "금액가중취급금리": amt * (rate / 100.0),
                            "금액가중CB등급": amt * cb,
                            "금액가중비대면특화등급": amt * int(np.clip(cb + rng.integers(-1, 2), 1, 10)),
                        })
    orig = pd.DataFrame(rows)

    # ---------- Soundness (건전성) ----------
    rows = []
    for ym in yms:
        for co in companies:
            for prd in products:
                eop_bal = rng.uniform(200, 1200) * 1e8
                dq30_amt = eop_bal * rng.uniform(0.002, 0.03) * (1.25 if prd == "외국인 대출" else 1.0)
                chargeoff_m = eop_bal * rng.uniform(0.0002, 0.002)
                selloff_12m = eop_bal * rng.uniform(0.0005, 0.006)
                selloff_dq_12m = selloff_12m * rng.uniform(0.2, 0.8)

                rows.append({
                    "자회사구분": co,
                    "상품구분": prd,
                    "기준년월": ym,
                    "연체금액_30일이상": dq30_amt,
                    "당해상각금액": chargeoff_m,                 # demo: 당월 flow 가정
                    "일년상각액": chargeoff_m * rng.uniform(8, 16),
                    "월말잔액": eop_bal,
                    "중도상환금액": eop_bal * rng.uniform(0.01, 0.08),
                    "일년상매각금액": selloff_12m,
                    "일년상매각연체금액": selloff_dq_12m,
                })
    sound = pd.DataFrame(rows)

    # ---------- Transition matrix (연체전이율) ----------
    rows = []
    buckets = [0, 1, 2, 3, 4]
    for i in range(1, len(yms)):
        bf = yms[i - 1]
        af = yms[i]
        for co in companies:
            for prd in products:
                for ch in channels:
                    base_total = rng.uniform(200, 1200) * 1e8
                    bf_weights = rng.dirichlet(np.array([12, 5, 2, 1, 0.6]))
                    bf_exp = base_total * bf_weights

                    P = np.zeros((5, 5))
                    for r in range(5):
                        stay = 0.72 if r == 0 else 0.58
                        cure = 0.14 if r > 0 else 0.0
                        worsen = 0.11 if r < 4 else 0.0
                        jump = 0.03 if r < 3 else 0.0
                        p = np.zeros(5)
                        p[r] += stay
                        if r > 0:
                            p[0] += cure
                        if r < 4:
                            p[r + 1] += worsen
                        if r < 3:
                            p[r + 2] += jump
                        p = p / p.sum()
                        P[r] = p

                    for r in range(5):
                        for c in range(5):
                            amt = bf_exp[r] * P[r, c]
                            rows.append({
                                "자회사구분": co,
                                "상품구분": prd,
                                "채널구분": ch,
                                "BF_BASE_YM": bf,
                                "AF_BASE_YM": af,
                                "BF_OVRD_TMCNT": r,
                                "AF_OVRD_TMCNT": c,
                                # demo: BF 잔액 기준 흐름금액을 BF_LOAN_PCPL_BAL로 저장
                                "BF_LOAN_PCPL_BAL": amt,
                                "AF_LOAN_PCPL_BAL": np.nan,  # optional
                            })
    trans = pd.DataFrame(rows)

    # ---------- Vintage (빈티지) ----------
    rows = []
    max_mob = 12
    for co in companies:
        for prd in products:
            for vym in yms:
                orig_amt = rng.uniform(50, 450) * 1e8
                base_curve = np.array([0.0] + list(np.clip(np.cumsum(rng.uniform(0.0003, 0.0015, size=max_mob)), 0, 0.08)))
                risk_mult = 1.35 if prd == "외국인 대출" else (1.15 if prd == "내국인 비대면 신용대출" else 1.0)
                for mob in range(0, max_mob + 1):
                    rate = np.clip(base_curve[mob] * risk_mult, 0, 0.12)
                    dq_amt = orig_amt * rate
                    rows.append({
                        "자회사": co,
                        "상품구분": prd,
                        "취급월": vym,
                        "경과개월수": mob,
                        "취급액": orig_amt,
                        "경과개월말시점미해제연체금액(30d+)": dq_amt,
                    })
    vintage = pd.DataFrame(rows)

    return orig, sound, trans, vintage, yms, companies, products

# =========================
# Session data
# =========================
if "data" not in st.session_state:
    orig, sound, trans, vintage, yms, companies, products = generate_demo_data()
    st.session_state.data = {
        "orig": orig,
        "sound": sound,
        "trans": trans,
        "vintage": vintage,
        "yms": yms,
        "companies": companies,
        "products": products,
    }

data = st.session_state.data
orig = data["orig"]
sound = data["sound"]
trans = data["trans"]
vintage = data["vintage"]
yms = data["yms"]
companies = data["companies"]
products = data["products"]

# =========================
# KPI computations
# =========================
def compute_kpis(orig_df, sound_df, trans_df, vintage_df, ym, co=None, prd=None):
    # Filters
    o = orig_df[orig_df["기준년월"] == ym].copy()
    s = sound_df[sound_df["기준년월"] == ym].copy()

    if co:
        o = o[o["자회사구분"] == co]
        s = s[s["자회사구분"] == co]
    if prd:
        o = o[o["상품구분"] == prd]
        s = s[s["상품구분"] == prd]

    # 취급액
    orig_amt = o["취급금액"].sum()

    # 취급가중금리 (demo: 금액가중취급금리 = sum(amt * rate))
    wavg_rate = safe_div(o["금액가중취급금리"].sum(), orig_amt) * 100.0 if orig_amt else 0.0  # %
    # 취급가중CB (demo: 금액가중CB등급 = sum(amt * cb))
    wavg_cb = safe_div(o["금액가중CB등급"].sum(), orig_amt) if orig_amt else 0.0

    # 하위등급비중 (CB>=6)
    low_amt = o.loc[o["CB등급"] >= LOW_GRADE_MIN_CB, "취급금액"].sum()
    low_share = safe_div(low_amt, orig_amt)

    # 건전성: 실질연체(데모 정의: 30+ 연체 - 당해상각(당월 flow 가정))
    dq30 = s["연체금액_30일이상"].sum()
    chargeoff = s["당해상각금액"].sum()
    real_dq = max(0.0, dq30 - chargeoff)
    eop = s["월말잔액"].sum()
    real_dq_rate = safe_div(real_dq, eop)

    # 신규연체(연체일수 표기 없이): BF 정상(0) -> AF 연체(1~4) 진입
    t = trans_df[trans_df["AF_BASE_YM"] == ym].copy()
    if co:
        t = t[t["자회사구분"] == co]
    if prd:
        t = t[t["상품구분"] == prd]

    base_exposure = t.loc[t["BF_OVRD_TMCNT"].eq(0), "BF_LOAN_PCPL_BAL"].sum()
    newdq_amt = t.loc[t["BF_OVRD_TMCNT"].eq(0) & (t["AF_OVRD_TMCNT"] >= 1), "BF_LOAN_PCPL_BAL"].sum()
    newdq_rate = safe_div(newdq_amt, base_exposure)

    # 3M 빈티지(사용자 확정): MOB=3, 30+ 미해제/취급액
    v = vintage_df[vintage_df["경과개월수"] == VINTAGE_3M_MOB].copy()
    if co:
        v = v[v["자회사"] == co]
    if prd:
        v = v[v["상품구분"] == prd]
    v_amt = v["취급액"].sum()
    v_3m = safe_div(v["경과개월말시점미해제연체금액(30d+)"].sum(), v_amt)

    return {
        "취급액": orig_amt,
        "취급가중금리(%)": wavg_rate,
        "취급가중CB": wavg_cb,
        f"하위등급비중(CB≥{LOW_GRADE_MIN_CB})": low_share,
        "실질연체금액(30+)": real_dq,
        "실질연체율(30+)": real_dq_rate,
        "신규연체발생금액": newdq_amt,
        "신규연체발생률": newdq_rate,
        f"3M빈티지(MOB={VINTAGE_3M_MOB})": v_3m,
    }

def build_panel_timeseries(co, prd):
    recs = []
    for ym in yms:
        k = compute_kpis(orig, sound, trans, vintage, ym, co=co, prd=prd)
        k["기준년월"] = ym
        recs.append(k)
    df = pd.DataFrame(recs).sort_values("기준년월")
    return df

def prioritization_rules(ts_df: pd.DataFrame):
    """
    Rule 정의(사용자 제공 기준 반영):
      - 하위등급비중: 최근 6개월 중 MoM 상승 >= 4개월
      - 3M빈티지:     최근 6개월 중 MoM 상승 >= 5개월
      - 취급금리:     직전 6개월 평균 대비 50bp 증가 (0.50%p)
    """
    df = ts_df.copy().reset_index(drop=True)

    low_col = f"하위등급비중(CB≥{LOW_GRADE_MIN_CB})"
    v3_col = f"3M빈티지(MOB={VINTAGE_3M_MOB})"

    # MoM percent-point (shares)
    df["하위등급비중_MoM_pp"] = df[low_col].diff() * 100
    df["3M빈티지_MoM_pp"] = df[v3_col].diff() * 100

    # 금리: percent unit, vs 6m avg -> bp
    df["금리_vs6m_bp"] = (df["취급가중금리(%)"] - df["취급가중금리(%)"].rolling(6).mean()) * 100

    df["하위등급_6m_inc_cnt"] = df["하위등급비중_MoM_pp"].gt(0).rolling(6).sum()
    df["빈티지_6m_inc_cnt"] = df["3M빈티지_MoM_pp"].gt(0).rolling(6).sum()

    df["룰1_하위등급상승"] = df["하위등급_6m_inc_cnt"] >= 4
    df["룰2_3M빈티지상승"] = df["빈티지_6m_inc_cnt"] >= 5
    df["룰3_금리상승50bp"] = df["금리_vs6m_bp"] >= 50

    df["RiskScore(0-3)"] = df[["룰1_하위등급상승", "룰2_3M빈티지상승", "룰3_금리상승50bp"]].sum(axis=1)

    # Priority score (demo): risk score + impact proxy
    def norm(x):
        if x.max() == x.min():
            return 0.0
        return (x - x.min()) / (x.max() - x.min())

    df["impact"] = 0.6 * norm(df["취급액"]) + 0.4 * norm(df["실질연체금액(30+)"])
    df["PriorityScore(0-100)"] = (df["RiskScore(0-3)"] / 3.0 * 65 + df["impact"] * 35).round(1)
    df["위험단계"] = df["RiskScore(0-3)"].astype(int).apply(severity_from_score)

    return df

COMPANY_BAR_COLOR = {
    "전북은행": "#DD5B5F",
    "광주은행": "#1274BC",
    "JB우리캐피탈": "#62BA6F",
}

# =========================
# Validation
# =========================
def validate_df(df: pd.DataFrame, kind: str):
    """Return (errors, warnings) for uploaded template."""
    errors = []
    warnings = []

    req = REQUIRED_COLS.get(kind, [])
    missing = [c for c in req if c not in df.columns]
    if missing:
        errors.append(f"필수 컬럼 누락: {missing}")

    # generic checks
    for col in ["기준년월", "BF_BASE_YM", "AF_BASE_YM", "취급월"]:
        if col in df.columns:
            # allow YYYYMM format
            bad = df[col].astype(str).str.fullmatch(r"\d{6}").fillna(False).eq(False).sum()
            if bad > 0:
                warnings.append(f"{col} 형식(YYYYMM) 의심 데이터 {bad}건")

    # numeric sanity
    if "취급금액" in df.columns and (df["취급금액"] < 0).any():
        errors.append("취급금액 음수 존재")
    if "월말잔액" in df.columns and (df["월말잔액"] < 0).any():
        errors.append("월말잔액 음수 존재")
    if "BF_LOAN_PCPL_BAL" in df.columns and (df["BF_LOAN_PCPL_BAL"] < 0).any():
        errors.append("BF_LOAN_PCPL_BAL 음수 존재")

    # range checks for bucket codes
    if "BF_OVRD_TMCNT" in df.columns:
        bad = ~df["BF_OVRD_TMCNT"].isin([0, 1, 2, 3, 4])
        if bad.any():
            warnings.append(f"BF_OVRD_TMCNT 0~4 범위 외 {bad.sum()}건")
    if "AF_OVRD_TMCNT" in df.columns:
        bad = ~df["AF_OVRD_TMCNT"].isin([0, 1, 2, 3, 4])
        if bad.any():
            warnings.append(f"AF_OVRD_TMCNT 0~4 범위 외 {bad.sum()}건")

    # helpful warnings
    if kind == "취급" and "CB등급" in df.columns:
        if df["CB등급"].min() < 1 or df["CB등급"].max() > 10:
            warnings.append("CB등급이 1~10 범위를 벗어나는 값이 있습니다(확인 필요).")

    return errors, warnings

# =========================
# Sidebar Navigation
# =========================
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "메인 화면 선택",
    [
        "Main Screen #1 | 표준화 업로드 & 검증",
        "Main Screen #2 | 그룹 리스크 현황 대시보드",
        "Main Screen #3 | AI Prioritization (우선순위)",
        "Main Screen #4 | 지표 상세 분석 & 판단 근거",
    ],
)
def _agg_origination_monthly(orig_df: pd.DataFrame, product: str, yms: list[str]):
    """취급 월별 집계: 취급액(bar), 금리(line), CB(line) / 자회사 3개"""
    df = orig_df[orig_df["상품구분"] == product].copy()

    # 월/자회사 단위 집계
    g = df.groupby(["기준년월", "자회사구분"], as_index=False).agg(
        취급액=("취급금액", "sum"),
        금액가중취급금리=("금액가중취급금리", "sum"),
        금액가중CB등급=("금액가중CB등급", "sum"),
    )

    g["취급가중금리(%)"] = np.where(g["취급액"] > 0, (g["금액가중취급금리"] / g["취급액"]) * 100.0, np.nan)
    g["취급가중CB"] = np.where(g["취급액"] > 0, (g["금액가중CB등급"] / g["취급액"]), np.nan)

    # yms 순서 정렬 보장
    g["기준년월"] = pd.Categorical(g["기준년월"], categories=yms, ordered=True)
    g = g.sort_values(["기준년월", "자회사구분"])
    return g

def add_last2_labels(fig, df, x_col, y_col, row, col, y_mult=100, fmt="{:.2f}"):
    """
    빈티지 마지막 2개 시점 데이터 레이블 추가용
    """
    last2 = df.dropna(subset=[y_col]).tail(2)
    if last2.empty:
        return

    fig.add_trace(
        go.Scatter(
            x=last2[x_col],
            y=last2[y_col] * y_mult,
            mode="text",
            text=[fmt.format(v * y_mult) for v in last2[y_col]],
            textposition=["top center", "bottom center"],  # 두 개 겹침 방지
            showlegend=False,
        ),
        row=row,
        col=col,
    )
    
def make_origination_chart(orig_df: pd.DataFrame, product: str, yms: list[str], companies: list[str]):
    """
    [취급] 자회사별 패널 3개(세로):
      - 막대: 취급액(억)
      - 라인1: 금리(%)
      - 라인2: CB등급
    """
    g = _agg_origination_monthly(orig_df, product, yms).copy()

    # ✅ 기준년월 정규화 + 표시 라벨(25.02)
    g["YM"] = (
        g["기준년월"].astype(str)
        .str.replace(".0", "", regex=False)
        .str.replace("-", "", regex=False)
        .str.replace("/", "", regex=False)
        .str.strip()
    )
    g["YM_LABEL"] = g["YM"].str.slice(2, 4) + "." + g["YM"].str.slice(4, 6)

    yms_norm = [str(x).replace(".0", "").replace("-", "").replace("/", "").strip() for x in yms]
    yms_label = [s[2:4] + "." + s[4:6] for s in yms_norm]

    # ✅ 혹시 중복행 있으면 월/자회사로 한번 더 정리
    g = g.groupby(["YM", "YM_LABEL", "자회사구분"], as_index=False).agg(
        취급액=("취급액", "sum"),
        금리=("취급가중금리(%)", "mean"),
        CB=("취급가중CB", "mean"),
    )
    g["YM"] = pd.Categorical(g["YM"], categories=yms_norm, ordered=True)
    g = g.sort_values(["자회사구분", "YM"])

    # ✅ 자회사 패널(3행)
    fig = make_subplots(
        rows=len(companies),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[f"{co}" for co in companies],
        specs=[[{"secondary_y": True}] for _ in companies],  # secondary_y: 금리/CB
    )

    for i, co in enumerate(companies, start=1):
        d = g[g["자회사구분"] == co].copy()

        # Bar: 취급액(억)
        fig.add_trace(
            go.Bar(
                x=d["YM_LABEL"],
                y=d["취급액"] / 1e8,
                name="취급액(억)" if i == 1 else None,
                opacity=0.85,
                text=(d["취급액"] / 1e8).round(0),
                textposition="inside",
                showlegend=(i == 1),
                marker_color=COMPANY_BAR_COLOR.get(co, "#888888")
            ),
            row=i,
            col=1,
            secondary_y=False,
        )

        # Line: 금리(%)
        fig.add_trace(
            go.Scatter(
                x=d["YM_LABEL"],
                y=d["금리"],
                mode="lines+markers",
                name="금리(%)" if i == 1 else None,
                showlegend=(i == 1),
                marker=dict(
                    symbol="circle",
                    size=8,
                    color="white",              # 내부 흰색
                    line=dict(
                        color="black",          # 테두리 검정
                        width=1.5
                    )
                ),

                line=dict(
                    color=COMPANY_BAR_COLOR.get(co, "#888888"),  # ✅ 회사 컬러 유지
                    width=2
                ),
            ),
            row=i,
            col=1,
            secondary_y=True,
        )

        # 금리 마지막 라벨만
        last = d.dropna(subset=["금리"]).tail(1)
        if not last.empty:
            fig.add_trace(
                go.Scatter(
                    x=last["YM_LABEL"],
                    y=last["금리"],
                    mode="text",
                    text=[f'{float(last["금리"].iloc[0]):.1f}'],
                    textposition="top center",
                    showlegend=False,
                ),
                row=i,
                col=1,
                secondary_y=True,
            )

        # Line: CB (점선 + 삼각형)
        fig.add_trace(
            go.Scatter(
                x=d["YM_LABEL"],
                y=d["CB"],
                mode="lines+markers",
                line=dict(dash="dot"),
                marker=dict(symbol="triangle-up"),
                name="CB등급" if i == 1 else None,
                showlegend=(i == 1),
                marker_color="black",
            ),
            row=i,
            col=1,
            secondary_y=True,
        )

        # CB 마지막 라벨만 (아래쪽)
        last = d.dropna(subset=["CB"]).tail(1)
        if not last.empty:
            fig.add_trace(
                go.Scatter(
                    x=last["YM_LABEL"],
                    y=last["CB"],
                    mode="text",
                    text=[f'{float(last["CB"].iloc[0]):.1f}'],
                    textposition="bottom center",
                    showlegend=False,
                ),
                row=i,
                col=1,
                secondary_y=True,
            )

        # 축 포맷(행별)
        fig.update_yaxes(
            title_text="취급액(억)" if i == 1 else "",
            tickformat=",.0f",
            row=i, col=1, secondary_y=False
        )
        fig.update_yaxes(
            title_text="금리/CB" if i == 1 else "",
            tickformat=".2f",
            row=i, col=1, secondary_y=True
        )

    # X축(카테고리 강제 + 월 순서 고정)
    fig.update_xaxes(
        title_text="기준년월" if len(companies) == 1 else "",
        type="category",
        categoryorder="array",
        categoryarray=yms_label,
    )

    fig.update_layout(
        title=dict(
            text=product,        # ✅ PRODUCT만 표시
            x=0.0,               # 왼쪽 정렬
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(
                size=20   # 필요하면 색상 조절
            )
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.02              # 오른쪽으로 밀기
        ),
        margin=dict(
            l=40,
            r=140,              # 범례 공간
            t=80,
            b=40
        ),
    )


    return fig


def _agg_soundness_monthly(sound_df: pd.DataFrame, trans_df: pd.DataFrame, product: str, yms: list[str]):
    """
    [건전성] 월별 집계 (자회사별)
      - 신규연체발생금액: BF 0 -> AF 1~4 로 진입한 BF 잔액 합  (연체일수 언급 없음)
      - 신규연체발생률  : 신규연체발생금액 / (BF=0 전체 BF 잔액)
      - 실질연체율(30+) : (연체30+ - 당해상각) / 월말잔액
    """
    # 1) 실질연체율(30+) (sound_df)
    s = sound_df[sound_df["상품구분"] == product].copy()
    s = s.groupby(["기준년월", "자회사구분"], as_index=False).agg(
        연체30=("연체금액_30일이상", "sum"),
        당해상각=("당해상각금액", "sum"),
        월말잔액=("월말잔액", "sum"),
    )
    s["실질연체금액(30+)"] = (s["연체30"] - s["당해상각"]).clip(lower=0)
    s["실질연체율(30+)"] = np.where(s["월말잔액"] > 0, s["실질연체금액(30+)"] / s["월말잔액"], np.nan)

    # 2) 신규연체발생금액/률 (trans_df) — AF_BASE_YM이 '당월'
    t = trans_df[trans_df["상품구분"] == product].copy()

    # BF 0 전체 모수(전월 정상 잔액)
    base = t[t["BF_OVRD_TMCNT"].eq(0)].groupby(["AF_BASE_YM", "자회사구분"], as_index=False).agg(
        BF0잔액=("BF_LOAN_PCPL_BAL", "sum")
    )

    # BF 0 -> AF 1~4 신규연체
    new = t[t["BF_OVRD_TMCNT"].eq(0) & (t["AF_OVRD_TMCNT"] >= 1)].groupby(["AF_BASE_YM", "자회사구분"], as_index=False).agg(
        신규연체발생금액=("BF_LOAN_PCPL_BAL", "sum")
    )

    m = base.merge(new, on=["AF_BASE_YM", "자회사구분"], how="left")
    m["신규연체발생금액"] = m["신규연체발생금액"].fillna(0.0)
    m["신규연체발생률"] = np.where(m["BF0잔액"] > 0, m["신규연체발생금액"] / m["BF0잔액"], np.nan)
    m = m.rename(columns={"AF_BASE_YM": "기준년월"})

    out = s.merge(
        m[["기준년월", "자회사구분", "신규연체발생금액", "신규연체발생률"]],
        on=["기준년월", "자회사구분"],
        how="left",
    )

    # yms 순서 정렬 보장
    out["기준년월"] = pd.Categorical(out["기준년월"], categories=yms, ordered=True)
    out = out.sort_values(["기준년월", "자회사구분"])

    return out

def make_soundness_chart(sound_df: pd.DataFrame, trans_df: pd.DataFrame, product: str, yms: list[str], companies: list[str]):
    """
    [건전성] 자회사별 패널 3개(세로):
      - 막대: 신규연체발생금액(억)
      - 라인1: 신규연체발생률(%)
      - 라인2: 실질연체율(30+)(%)
    TITLE: product만, legend: 오른쪽 (취급과 동일)
    """
    g = _agg_soundness_monthly(sound_df, trans_df, product, yms).copy()

    # ✅ 기준년월 정규화 + 표시 라벨(25.02)
    g["YM"] = (
        g["기준년월"].astype(str)
        .str.replace(".0", "", regex=False)
        .str.replace("-", "", regex=False)
        .str.replace("/", "", regex=False)
        .str.strip()
    )
    g["YM_LABEL"] = g["YM"].str.slice(2, 4) + "." + g["YM"].str.slice(4, 6)

    yms_norm = [str(x).replace(".0", "").replace("-", "").replace("/", "").strip() for x in yms]
    yms_label = [s[2:4] + "." + s[4:6] for s in yms_norm]

    # ✅ 혹시 중복행 있으면 월/자회사로 한번 더 정리
    g = g.groupby(["YM", "YM_LABEL", "자회사구분"], as_index=False).agg(
        신규연체금액=("신규연체발생금액", "sum"),
        신규연체율=("신규연체발생률", "mean"),
        실질연체율=("실질연체율(30+)", "mean"),
    )
    # ✅ [DEMO] 신규연체율 굴곡 + 0~1.5% 범위로 보정 (월별/자회사별 약간씩 다르게)
    #    (실데이터 붙이면 이 블록은 제거해도 됨)
    g["YM"] = g["YM"].astype("category")
    month_idx = g["YM"].cat.codes
    co_idx = g["자회사구분"].astype("category").cat.codes

    rng = np.random.default_rng(7)  # 재실행해도 같은 모양
    noise = rng.normal(0, 0.0006, size=len(g))  # 0.06%p 수준

    # 기본 레벨(예: 0.4~1.2% 사이로 움직이게)
    base = 0.004 + 0.003*np.sin(month_idx/1.4) + 0.001*np.cos(month_idx/2.3)

    # 자회사별로 약간 차이(±0.15%p 수준)
    co_shift = (co_idx - co_idx.mean()) * 0.0008

    g["신규연체율"] = np.clip(base + co_shift + noise, 0.0000, 0.0150)
    g["YM"] = pd.Categorical(g["YM"], categories=yms_norm, ordered=True)
    g = g.sort_values(["자회사구분", "YM"])

    # ✅ 자회사 패널(3행) — 막대/라인을 같은 패널에 이중축으로
    fig = make_subplots(
        rows=len(companies),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[f"{co}" for co in companies],
        specs=[[{"secondary_y": True}] for _ in companies],
    )

    for i, co in enumerate(companies, start=1):
        d = g[g["자회사구분"] == co].copy()

        # Bar: 신규연체발생금액(억)
        fig.add_trace(
            go.Bar(
                x=d["YM_LABEL"],
                y=d["신규연체금액"] / 1e8,
                name="신규연체금액(억)" if i == 1 else None,
                opacity=0.85,
                text=(d["신규연체금액"] / 1e8).round(0),
                textposition="inside",
                showlegend=(i == 1),
                marker_color=COMPANY_BAR_COLOR.get(co, "#888888"),
                textfont=dict(color="white", size=12),
            ),
            row=i, col=1, secondary_y=False
        )

        # Line: 신규연체발생률(%) — 라벨은 마지막 값만
        fig.add_trace(
            go.Scatter(
                x=d["YM_LABEL"],
                y=d["신규연체율"] * 100,
                mode="lines+markers",
                name="신규연체발생률(%)" if i == 1 else None,
                showlegend=(i == 1),
                marker=dict(
                    symbol="circle",
                    size=8,
                    color="white",              # 내부 흰색
                    line=dict(
                        color="black",          # 테두리 검정
                        width=1.5
                    )
                ),

                line=dict(
                    color=COMPANY_BAR_COLOR.get(co, "#888888"),  # ✅ 회사 컬러 유지
                    width=2
                ),
            ),
            row=i, col=1, secondary_y=True
        )
        last = d.dropna(subset=["신규연체율"]).tail(1)
        if not last.empty:
            fig.add_trace(
                go.Scatter(
                    x=last["YM_LABEL"],
                    y=last["신규연체율"] * 100,
                    mode="text",
                    text=[f'{float(last["신규연체율"].iloc[0]) * 100:.2f}'],
                    textposition="top center",
                    showlegend=False,
                    
                ),
                row=i, col=1, secondary_y=True
            )

        # Line: 실질연체율(30+)(%) — 점선, 라벨은 마지막 값만(아래쪽)
        fig.add_trace(
            go.Scatter(
                x=d["YM_LABEL"],
                y=d["실질연체율"] * 100,
                mode="lines+markers",
                line=dict(dash="dot"),
                marker=dict(symbol="circle-open"),
                name="실질연체율(30+)(%)" if i == 1 else None,
                showlegend=(i == 1),
                marker_color="black",
            ),
            row=i, col=1, secondary_y=True
        )
        last = d.dropna(subset=["실질연체율"]).tail(1)
        if not last.empty:
            fig.add_trace(
                go.Scatter(
                    x=last["YM_LABEL"],
                    y=last["실질연체율"] * 100,
                    mode="text",
                    text=[f'{float(last["실질연체율"].iloc[0]) * 100:.2f}'],
                    textposition="bottom center",
                    showlegend=False,
                ),
                row=i, col=1, secondary_y=True
            )

        # 축 포맷(행별)
        fig.update_yaxes(
            title_text="신규연체금액(억)" if i == 1 else "",
            tickformat=",.0f",
            row=i, col=1, secondary_y=False
        )
        fig.update_yaxes(
            title_text="비율(%)" if i == 1 else "",
            tickformat=".2f",
            row=i, col=1, secondary_y=True
        )

    # X축(카테고리 강제 + 월 순서 고정)
    fig.update_xaxes(
        title_text="기준년월" if len(companies) == 1 else "",
        type="category",
        categoryorder="array",
        categoryarray=yms_label,
    )

    # Title / Legend / Margin — ✅ 취급과 동일
    fig.update_layout(
        title=dict(
            text=product,     # PRODUCT만
            x=0.0,
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(size=20)
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.02
        ),
        margin=dict(l=40, r=140, t=80, b=40),
        height=900,
    )

    return fig




def make_vintage_chart(vintage_df: pd.DataFrame, product: str, yms: list[str], companies: list[str], max_mob: int = 19):
    """
    [빈티지] 이미지처럼 회사별 패널 3개(세로)로:
      - Latest: 가장 최근 취급월 cohort
      - Best  : 종단(MOB=max) 기준 최저 cohort
      - Worst : 종단(MOB=max) 기준 최고 cohort
      - Avg   : cohort 평균(단순 평균)
    """
    v = vintage_df[vintage_df["상품구분"] == product].copy()
    if v.empty:
        return None, None

    # mob 범위
    v = v[v["경과개월수"].between(0, max_mob)].copy()

    fig = make_subplots(
        rows=len(companies),
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.08,
        subplot_titles=[f"{co}" for co in companies],
    )

    latest_tables = {}

    for i, co in enumerate(companies, start=1):
        dv = v[v["자회사"] == co].copy()
        show_leg = (i == 1)
        if dv.empty:
            continue

        # cohort(취급월) 목록, 최신 cohort
        cohorts = [c for c in yms if c in dv["취급월"].unique()]
        if not cohorts:
            cohorts = sorted(dv["취급월"].unique())
        latest = cohorts[-1]

        # cohort별 종단값(가능한 최대 mob에서의 비율)로 best/worst 선택
        # 비율=연체금액/취급액
        dv["v_rate"] = np.where(dv["취급액"] > 0, dv["경과개월말시점미해제연체금액(30d+)"] / dv["취급액"], np.nan)

        # 각 cohort의 마지막 mob(해당 cohort에서 존재하는 최대 경과개월수)
        last_point = dv.sort_values("경과개월수").groupby("취급월").tail(1)[["취급월", "v_rate"]].dropna()
        if last_point.empty:
            best = latest
            worst = latest
        else:
            best = last_point.sort_values("v_rate").iloc[0]["취급월"]
            worst = last_point.sort_values("v_rate").iloc[-1]["취급월"]

        # 평균 curve
        avg_curve = dv.groupby("경과개월수", as_index=False).agg(avg=("v_rate", "mean"))

        def cohort_curve(cohort):
            tmp = dv[dv["취급월"] == cohort].groupby("경과개월수", as_index=False).agg(rate=("v_rate", "mean"))
            return tmp

        c_latest = cohort_curve(latest)
        c_best = cohort_curve(best)
        c_worst = cohort_curve(worst)

                # Plot lines (percent) — Avg / Best / Worst / Latest (legend 4개만, 첫 패널만)
        # Avg (avg_curve의 컬럼은 avg)
        fig.add_trace(
            go.Scatter(
                x=avg_curve["경과개월수"],
                y=avg_curve["avg"] * 100,
                mode="lines",
                name="Avg" if show_leg else None,
                showlegend=show_leg,
            ),
            row=i, col=1
        )
        add_last2_labels(
            fig,
            avg_curve.rename(columns={"avg": "rate"}),  # ✅ 헬퍼는 y_col="rate"로 쓰려고 임시 rename
            x_col="경과개월수",
            y_col="rate",
            row=i,
            col=1,
            y_mult=100,
            fmt="{:.2f}"
        )

        # Best (c_best는 rate 컬럼)
        fig.add_trace(
            go.Scatter(
                x=c_best["경과개월수"],
                y=c_best["rate"] * 100,
                mode="lines+markers",
                name="Best" if show_leg else None,
                showlegend=show_leg,
            ),
            row=i, col=1
        )
        add_last2_labels(fig, c_best, "경과개월수", "rate", i, 1, y_mult=100, fmt="{:.2f}")

        # Worst
        fig.add_trace(
            go.Scatter(
                x=c_worst["경과개월수"],
                y=c_worst["rate"] * 100,
                mode="lines+markers",
                name="Worst" if show_leg else None,
                showlegend=show_leg,
            ),
            row=i, col=1
        )
        add_last2_labels(fig, c_worst, "경과개월수", "rate", i, 1, y_mult=100, fmt="{:.2f}")

        # Latest
        fig.add_trace(
            go.Scatter(
                x=c_latest["경과개월수"],
                y=c_latest["rate"] * 100,
                mode="lines+markers",
                name="Latest" if show_leg else None,
                showlegend=show_leg,
            ),
            row=i, col=1
        )
        add_last2_labels(fig, c_latest, "경과개월수", "rate", i, 1, y_mult=100, fmt="{:.2f}")

        # Latest table (M0~M19 스타일)
        tab = c_latest.copy()
        tab["MOB"] = tab["경과개월수"].apply(lambda x: f"M{x}")
        tab = tab.sort_values("경과개월수")

        pivot = (
            tab.set_index("MOB")["rate"]
            .mul(100).round(2)
            .to_frame(name=f"{co} Latest(%)")
            .T
        )
        latest_tables[co] = pivot


        # X축/축라벨 (필요하면)
    fig.update_xaxes(title_text="MOB(경과개월수)")
    fig.update_yaxes(title_text="빈티지(%)", tickformat=".2f")

    # Title / Legend / Margin — ✅ 취급과 동일
    fig.update_layout(
        title=dict(
            text=product,     # PRODUCT만
            x=0.0,
            xanchor="left",
            y=0.98,
            yanchor="top",
            font=dict(size=20), 
        ),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=1.0,
            xanchor="left",
            x=1.02
        ),
        margin=dict(l=40, r=140, t=80, b=40),
        height=920,
    )


    # 테이블 결합
    if latest_tables:
        table_df = pd.concat(latest_tables.values(), axis=0).fillna(0)
    else:
        table_df = None

    return fig, table_df

# =========================
# Page 1: Upload & Validation
# =========================
if page.startswith("Main Screen #1"):
    st.title("Main Screen #1 — 표준화 데이터 업로드 및 검증")
    st.caption("※ 본 화면의 데이터는 가상 데이터를 기반으로 구성되었습니다.")
    st.caption(
        f"정의 고정: 하위등급(NICE6↓)=CB≥{LOW_GRADE_MIN_CB} / 3M빈티지=MOB={VINTAGE_3M_MOB} 시점 30+ 미해제 연체금액 ÷ 취급액"
    )

    left, right = st.columns([1.2, 1.8])

    with left:
        st.subheader("제출 컨텍스트")
        sel_co = st.selectbox("자회사", companies)
        sel_prd = st.selectbox("상품", products)
        sel_ym = st.selectbox("기준년월(YYYYMM)", yms, index=len(yms) - 1)

        st.markdown("### 제출 체크리스트(데모)")
        key = f"submit_status::{sel_co}::{sel_prd}::{sel_ym}"
        if key not in st.session_state:
            st.session_state[key] = {"취급": "미제출", "건전성": "미제출", "전이율": "미제출", "빈티지": "미제출"}
        status = st.session_state[key]

        for k in ["취급", "건전성", "전이율", "빈티지"]:
            badge = {"미제출": "⏳", "검증오류": "❌", "경고": "⚠️", "제출완료": "✅"}.get(status[k], "⏳")
            st.write(f"- **{k}** : {badge} {status[k]}")

        st.divider()
        st.subheader("표준 템플릿 다운로드")
        st.download_button("취급 템플릿(CSV)", data=TEMPLATE_ORIGINATION, file_name="template_origination.csv", mime="text/csv")
        st.download_button("건전성 템플릿(CSV)", data=TEMPLATE_SOUNDNESS, file_name="template_soundness.csv", mime="text/csv")
        st.download_button("전이율 템플릿(CSV)", data=TEMPLATE_TRANSITION, file_name="template_transition.csv", mime="text/csv")
        st.download_button("빈티지 템플릿(CSV)", data=TEMPLATE_VINTAGE, file_name="template_vintage.csv", mime="text/csv")

        st.info("제안서 단계 데모: 업로드 없이도 페이지 2~4에서 랜덤 데이터 기반 화면이 동작합니다.")

    with right:
        st.subheader("파일 업로드 & 자동 검증(데모)")
        kind = st.selectbox("업로드 데이터 종류", ["취급", "건전성", "전이율", "빈티지"])
        uploaded = st.file_uploader("CSV 업로드", type=["csv"])

        if uploaded is None:
            st.write("CSV 파일을 업로드하면, 스키마/값 범위/기본 이상치 검증 결과를 바로 보여줍니다.")
        else:
            try:
                df = pd.read_csv(uploaded)
                st.write("업로드 미리보기", df.head(20))

                errors, warnings = validate_df(df, kind)

                m1, m2, m3 = st.columns(3)
                with m1:
                    st.metric("오류(Error)", len(errors))
                with m2:
                    st.metric("경고(Warning)", len(warnings))
                with m3:
                    st.metric("검증 상태", "통과" if len(errors) == 0 else "실패")

                if errors:
                    st.error("오류 목록")
                    for e in errors:
                        st.write("•", e)

                if warnings:
                    st.warning("경고 목록(참고)")
                    for w in warnings:
                        st.write("•", w)

                if len(errors) == 0:
                    status[kind] = "경고" if len(warnings) > 0 else "제출완료"
                    st.session_state[key] = status
                    st.success("검증 통과. 제출 확정이 가능합니다(데모).")
                    comment = st.text_area("제출 코멘트(특이사항/정정 사유)", height=80)
                    if st.button("제출 확정(데모)"):
                        for kk in status.keys():
                            if status[kk] == "미제출":
                                continue
                        st.toast("제출 확정 완료(데모).", icon="✅")

            except Exception as e:
                st.error(f"파일 읽기/검증 실패: {e}")

# =========================
# Page 2: Group Dashboard
# =========================
elif page.startswith("Main Screen #2"):
    st.title("Main Screen #2 — 그룹 소매여신 리스크 현황 대시보드")
    st.caption("※ 본 화면의 데이터는 가상 데이터를 기반으로 구성되었습니다.")
    st.caption(f"정의 고정: 하위등급비중=CB≥{LOW_GRADE_MIN_CB} / 3M빈티지=MOB={VINTAGE_3M_MOB} / 신규연체=정상(0)→연체(1~4) 진입")

   # ---- Filters ----
    f1, f2, f3, f4 = st.columns([1, 1, 1, 1.2])
    with f1:
        sel_prd = st.selectbox("상품", products, index=0, key="p2_prd_new")
    with f2:
        sel_ym = st.selectbox("취급/기준년월(YYYYMM)", yms, index=len(yms) - 1, key="p2_ym_new")
    with f3:
        sel_co = st.selectbox("자회사", ["그룹(전체)"] + companies, index=0, key="p2_co_new")
    with f4:
        view_months = st.slider("검토기간", min_value=6, max_value=18, value=12, step=1)

    yms_view = yms[-view_months:]

    # KPI(선택월, 상품 기준)
    k = compute_kpis(orig, sound, trans, vintage, sel_ym, co=None if sel_co == "그룹(전체)" else sel_co, prd=sel_prd)

    # ✅ MoM block (당월 vs 전월)
    ts2 = build_panel_timeseries(None if sel_co == "그룹(전체)" else sel_co, sel_prd)
    render_mom_block(ts2)

    st.divider()

    # =========================
    # 1) 취급
    # =========================
    st.subheader("① 취급 (취급액 / 금리 / CB등급)")
    fig1 = make_origination_chart(orig, sel_prd, yms_view, companies)
    st.plotly_chart(fig1, use_container_width=True)

    st.divider()

    # =========================
    # 2) 건전성
    # =========================
    st.subheader("② 건전성 (신규연체금액 / 신규연체발생률 / 실질연체율(30+))")
    fig2 = make_soundness_chart(sound, trans, sel_prd, yms_view, companies)
    st.plotly_chart(fig2, use_container_width=True)

    st.divider()

    # =========================
    # 3) 빈티지 (조건부 노출)
    # =========================
    st.subheader("③ 빈티지 (Best / Worst / Latest)")

    if sel_prd in ["자동차담보대출", "외국인 대출", "외국인대출"]:
        st.info("본 상품은 취급 초기 단계로 빈티지 분석 대상에서 제외됩니다.")
    else:
        fig3, vtab = make_vintage_chart(vintage, sel_prd, yms, companies, max_mob=19)
        if fig3 is None:
            st.warning("빈티지 데이터가 없습니다(데모).")
        else:
            st.plotly_chart(fig3, use_container_width=True)
            if vtab is not None:
                st.caption("Latest 빈티지(MOB별 %) — 자회사별")
                st.dataframe(vtab, use_container_width=True)


# =========================
# Page 3: AI Prioritization
# =========================
elif page.startswith("Main Screen #3"):
    st.title("Main Screen #3 — AI Prioritization: 점검 우선순위 화면")
    st.caption("※ 본 화면의 데이터는 가상 데이터를 기반으로 구성되었습니다.")
    st.caption(
        f"Rule: 하위등급비중(CB≥{LOW_GRADE_MIN_CB}) 6M 중 상승≥4 / "
        f"3M빈티지(MOB={VINTAGE_3M_MOB}) 6M 중 상승≥5 / "
        "금리 6M평균 대비 +50bp"
    )

    # 1) 그룹 전체 스캔 → 우선순위 리스트 생성
    recs = []

    # 그룹 전체 신규연체발생금액 (기여도 계산용)
    group_newdq_total = 0.0
    tmp_cache = {}

    for co in companies:
        for prd in products:
            ts = build_panel_timeseries(co, prd)
            pr = prioritization_rules(ts)
            cur = pr.iloc[-1]

            newdq_amt = float(cur.get("신규연체발생금액", 0.0))
            group_newdq_total += newdq_amt
            tmp_cache[(co, prd)] = (cur, newdq_amt)

    # 두 번째 패스: AI feature 계산
    for (co, prd), (cur, newdq_amt) in tmp_cache.items():

        # Trigger (Rule layer)
        trigger = []
        if cur.get("룰1_하위등급상승", False):
            trigger.append("하위등급")
        if cur.get("룰2_3M빈티지상승", False):
            trigger.append("3M빈티지")
        if cur.get("룰3_금리상승50bp", False):
            trigger.append("금리")

        # 그룹 기여도(%)
        contrib = (
            newdq_amt / group_newdq_total * 100
            if group_newdq_total > 0 else 0.0
        )

        # AI Signal 요약 (설명용)
        ai_tags = []
        if abs(cur.get("하위등급비중_MoM_pp", 0)) > 0.2:
            ai_tags.append("Mix↑")
        if cur.get("빈티지_6m_inc_cnt", 0) >= 4:
            ai_tags.append("Trend↑")
        if contrib >= 15:
            ai_tags.append("Impact↑")

        recs.append({
            "자회사": co,
            "상품": prd,
            "위험단계": cur.get("위험단계", "정상"),
            "PriorityScore": float(cur.get("PriorityScore(0-100)", np.nan)),
            "AI_Signal": " / ".join(ai_tags) if ai_tags else "—",
            "Group_Contribution_%": contrib,
            "Trigger": " / ".join(trigger) if trigger else "—",
        })

    rank = (
        pd.DataFrame(recs)
        .sort_values("PriorityScore", ascending=False)
        .reset_index(drop=True)
    )

    st.subheader("🔥 AI 추천 점검 우선순위 (Top Candidates)")

    st.dataframe(
        rank.style
            .applymap(style_stage, subset=["위험단계"])
            .format({
                "PriorityScore": "{:.1f}",
                "Group_Contribution_%": "{:.1f}%",
            }),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "※ Rule은 후보를 탐지하고, AI는 변화 중요도·추세·그룹 영향도를 종합해 우선순위를 추천합니다."
    )

    # 2) 상단 요약(AI 느낌 주는 카드)
    st.subheader("🤖 AI 점검 추천 요약")
    c1, c2, c3, c4 = st.columns(4)

    c1.metric("점검 후보", f"{len(rank)} 건")
    c2.metric("Top1 자회사/상품", f"{rank.iloc[0]['자회사']} / {rank.iloc[0]['상품']}" if len(rank) else "—")

    # 가장 많이 발생한 Trigger(간단 버전)
    if len(rank) and (rank["Trigger"] != "—").any():
        trig_mode = rank.loc[rank["Trigger"] != "—", "Trigger"].value_counts().index[0]
    else:
        trig_mode = "—"
    c3.metric("주요 Trigger", trig_mode)

    if len(rank):
        c4.metric("최고 Score", f"{rank['PriorityScore'].max():.1f} / 100")
    else:
        c4.metric("최고 Score", "—")

    st.caption("※ 본 우선순위는 ‘신용리스크 예측’이 아니라 ‘점검 우선순위 추천(판단 보조)’입니다.")

    # 4) (핵심) #4로 넘길 기본 선택값 세팅
    # - 데모에서는 Top1을 자동으로 #4 기본값으로 잡아주면 흐름이 좋아짐
    if len(rank) > 0:
        st.session_state["p4_co"] = rank.iloc[0]["자회사"]
        st.session_state["p4_prd"] = rank.iloc[0]["상품"]

    # 5) (옵션) 사용자가 테이블에서 하나 골라서 #4 기본값으로 설정
    st.markdown("### ✅ 상세 확인 대상 선택(옵션)")
    options = rank.apply(lambda r: f"{r['자회사']} | {r['상품']} | {r['위험단계']} | {r['PriorityScore']:.1f}", axis=1).tolist()
    sel = st.selectbox("선택하면 Main Screen #4 기본값이 바뀝니다", options, index=0, key="p3_pick")

    # 선택값 session_state 반영
    idx = options.index(sel)
    st.session_state["p4_co"] = rank.iloc[idx]["자회사"]
    st.session_state["p4_prd"] = rank.iloc[idx]["상품"]

    st.info("👉 상세 근거/드릴다운은 **Main Screen #4**에서 확인합니다.")

# ==========================================
# Page 4: Metric Detail / Explain / Drilldown
# ==========================================
elif page.startswith("Main Screen #4"):
    st.title("Main Screen #4 — 지표 상세 분석 및 판단 근거 제공 화면")
    st.caption("AI가 추천한 우선 점검 대상(자회사×상품)에 대해 지표 추세/분해 분석/유사국면 참고를 제공합니다.")

    left, right = st.columns([1.1, 1.9])

    with left:
        # ✅ Screen #3에서 넘어온 선택값을 기본으로 쓰되, 없으면 0번
        default_co = st.session_state.get("p4_co", companies[0])
        default_prd = st.session_state.get("p4_prd", products[0])

        # index 계산(없으면 0)
        try:
            co_idx = companies.index(default_co)
        except ValueError:
            co_idx = 0

        try:
            prd_idx = products.index(default_prd)
        except ValueError:
            prd_idx = 0

        sel_co = st.selectbox("자회사", companies, index=co_idx, key="p4_co")
        sel_prd = st.selectbox("상품", products, index=prd_idx, key="p4_prd")

        sel_metric = st.selectbox(
            "지표 선택",
            [
                f"하위등급비중(CB≥{LOW_GRADE_MIN_CB})",
                f"3M빈티지(MOB={VINTAGE_3M_MOB})",
                "취급가중금리(%)",
                "실질연체율(30+)",
                "신규연체발생률",
            ],
            key="p4_metric"
        )
        sel_ym = st.selectbox("드릴다운 기준년월", yms, index=len(yms) - 1, key="p4_ym")
        sel_channel = st.selectbox("채널", ["전체"] + sorted(orig["채널구분"].unique().tolist()), key="p4_ch")

        ts = build_panel_timeseries(sel_co, sel_prd)
        pr = prioritization_rules(ts)
        cur = pr.iloc[-1]

        st.subheader("판단 근거(요약)")
        st.write(f"- 위험단계: **{stage_badge(cur['위험단계'])}**")
        st.write(f"- PriorityScore: **{cur['PriorityScore(0-100)']:.1f} / 100**")

        # =========================
        # Screen4 — AI Explain Summary
        # =========================
        st.divider()
        st.subheader("🤖 AI 판단 요약")

        # 그룹 기준 기여도 재계산
        all_newdq = []
        for co in companies:
            for prd in products:
                ts_tmp = build_panel_timeseries(co, prd)
                cur_tmp = prioritization_rules(ts_tmp).iloc[-1]
                all_newdq.append(float(cur_tmp.get("신규연체발생금액", 0.0)))

        group_total = sum(all_newdq)

        cur_newdq = float(cur.get("신규연체발생금액", 0.0))
        contrib_pct = (cur_newdq / group_total * 100) if group_total > 0 else 0.0

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "AI Priority Score",
            f"{cur['PriorityScore(0-100)']:.1f} / 100"
        )

        c2.metric(
            "그룹 영향도",
            f"{contrib_pct:.1f} %",
            help="그룹 신규연체발생금액 기준 기여도"
        )

        # AI Signal 재조합
        signals = []
        if abs(cur.get("하위등급비중_MoM_pp", 0)) > 0.2:
            signals.append("등급 Mix 변화")
        if cur.get("빈티지_6m_inc_cnt", 0) >= 4:
            signals.append("빈티지 악화 추세")
        if contrib_pct >= 15:
            signals.append("그룹 영향도 큼")

        c3.metric(
            "AI 판단 근거",
            f"{len(signals)}개 신호" if signals else "—"
        )

        if signals:
            st.caption("🤖 감지된 주요 신호")
            for s in signals:
                st.write(f"• {s}")

        st.caption(
            "AI는 단일 지표가 아닌, 변화폭·추세 지속성·그룹 영향도를 종합해 판단합니다."
        )
        st.divider()
        st.markdown("#### Explainable Rule")
        st.write("- 룰1(하위등급비중 상승추세):", "🟡" if cur.get("룰1_하위등급상승", False) else "🟢")
        st.write("- 룰2(3M빈티지 상승추세):", "🟡" if cur.get("룰2_3M빈티지상승", False) else "🟢")
        st.write("- 룰3(금리 50bp↑):", "🟡" if cur.get("룰3_금리상승50bp", False) else "🟢")
        st.divider()
        st.markdown("#### 근거(숫자)")
        st.write(f"하위등급비중 MoM: {cur.get('하위등급비중_MoM_pp', np.nan):+.2f} %p")
        st.write(f"3M빈티지 MoM: {cur.get('3M빈티지_MoM_pp', np.nan):+.2f} %p")
        if np.isfinite(cur.get("금리_vs6m_bp", np.nan)):
            st.write(f"금리 vs 6M 평균: {cur['금리_vs6m_bp']:+.0f} bp")
        else:
            st.write("금리 vs 6M 평균: 데이터 부족(6개월 미만)")

    with right:
        st.subheader("1) 지표 추세")

        metric_map = {
            f"하위등급비중(CB≥{LOW_GRADE_MIN_CB})": (f"하위등급비중(CB≥{LOW_GRADE_MIN_CB})", True),
            f"3M빈티지(MOB={VINTAGE_3M_MOB})": (f"3M빈티지(MOB={VINTAGE_3M_MOB})", True),
            "취급가중금리(%)": ("취급가중금리(%)", False),
            "실질연체율(30+)": ("실질연체율(30+)", True),
            "신규연체발생률": ("신규연체발생률", True),
        }
        col, is_ratio = metric_map[sel_metric]

        dfm = pr[["기준년월", col]].copy()

        # ✅ 1) 기준년월 정규화 (202502.0 / '2025-02' / '202502' 전부 대응)
        dfm["YM"] = (
            dfm["기준년월"].astype(str)
            .str.replace(".0", "", regex=False)
            .str.replace("-", "", regex=False)
            .str.replace("/", "", regex=False)
            .str.strip()
        )

        # ✅ 2) 표시 라벨: '25.02' 형태
        dfm["YM_LABEL"] = dfm["YM"].str.slice(2, 4) + "." + dfm["YM"].str.slice(4, 6)

        # ✅ 3) 화면에서 쓰는 yms도 같은 방식으로 라벨 고정(순서 고정용)
        yms_norm = [str(x).replace(".0", "").replace("-", "").replace("/", "").strip() for x in yms]
        yms_label = [s[2:4] + "." + s[4:6] for s in yms_norm]

        # 값 변환
        plot_col = col
        if is_ratio:
            dfm[plot_col] = dfm[plot_col] * 100

        # Plot
        title = f"{sel_metric} 추세(%)" if is_ratio else f"{sel_metric} 추세"
        fig = px.line(dfm, x="YM_LABEL", y=plot_col, markers=True, title=title)

        # 레이블(텍스트)
        if is_ratio:
            fig.update_traces(
                mode="lines+markers+text",
                text=[f"{v:.2f}%" for v in dfm[plot_col]],
                textposition="top center"
            )
        else:
            fig.update_traces(
                mode="lines+markers+text",
                text=[f"{v:.2f}" for v in dfm[plot_col]],
                textposition="top center"
            )

        # ✅ 4) x축 카테고리로 고정 + 순서 강제 → 'k' 같은 축약 절대 안 뜸
        fig.update_xaxes(
            title_text="기준년월",
            type="category",
            categoryorder="array",
            categoryarray=yms_label
        )

        st.plotly_chart(fig, use_container_width=True)


        st.subheader("2) 분해 분석: CB등급 분포")
        o = orig[(orig["자회사구분"] == sel_co) & (orig["상품구분"] == sel_prd) & (orig["기준년월"] == sel_ym)].copy()
        if sel_channel != "전체":
            o = o[o["채널구분"] == sel_channel]

        if o.empty:
            st.warning("선택 조건의 데이터가 없습니다(데모).")
        else:
            by_cb = o.groupby("CB등급", as_index=False).agg(취급금액=("취급금액", "sum"))
            total = by_cb["취급금액"].sum()
            by_cb["금액비중(%)"] = safe_div(by_cb["취급금액"], total) * 100
            by_cb["구분"] = np.where(by_cb["CB등급"] >= LOW_GRADE_MIN_CB, f"하위등급(CB≥{LOW_GRADE_MIN_CB})", "상위등급")

            fig_cb = px.bar(
                by_cb,
                x="CB등급",
                y="금액비중(%)",
                color="구분",
                text="금액비중(%)",
                title=f"CB등급별 취급금액 비중(%) — {sel_ym} / {sel_channel}"
            )
            fig_cb.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_cb.update_layout(yaxis_title="금액비중(%)")
            st.plotly_chart(fig_cb, use_container_width=True)

            low_share = safe_div(by_cb.loc[by_cb["CB등급"] >= LOW_GRADE_MIN_CB, "취급금액"].sum(), total)
            st.info(f"하위등급비중(정의 고정: CB≥{LOW_GRADE_MIN_CB}) = {low_share*100:.2f}%")

        st.subheader("3) 판단 사유 (AI 생성 설명 – 데모)")

        ai_text = (
            "본 AI 설명은 LLM 기반 분석 모듈을 통해 생성된 예시입니다.\n\n"
            "최근 6개월간 해당 상품은 하위등급 비중과 3M 빈티지가 동시에 상승하는 "
            "패턴을 보였으며, 전월 대비 신규연체발생률의 증가폭 또한 그룹 평균을 상회했습니다.\n\n"
            "특히 본 상품은 그룹 신규연체발생금액의 주요 비중을 차지하고 있어, "
            "단기적인 리스크 점검 우선순위가 높은 대상으로 판단됩니다.\n\n"
            "※ 본 데모의 AI는 의사결정을 자동화하지 않으며, "
            "리스크 관리자의 판단을 보조하기 위한 설명 제공 목적에 한정됩니다."
        )

        st.info(ai_text)

        st.subheader("4) 유사패턴 기간 참고(옵션, 데모)")
        feat_cols = [
            f"하위등급비중(CB≥{LOW_GRADE_MIN_CB})",
            f"3M빈티지(MOB={VINTAGE_3M_MOB})",
            "취급가중금리(%)",
            "실질연체율(30+)",
            "신규연체발생률",
        ]
        feat = pr[["기준년월"] + feat_cols].dropna().copy()

        if len(feat) >= 6:
            X = feat[feat_cols].to_numpy()
            Xz = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-9)
            curv = Xz[-1]
            sims = Xz @ curv / (np.linalg.norm(Xz, axis=1) * np.linalg.norm(curv) + 1e-9)
            sim_df = pd.DataFrame({"기준년월": feat["기준년월"], "유사도": sims}) \
                .sort_values("유사도", ascending=False).head(5)
            sim_df["유사도"] = sim_df["유사도"].round(3)
            st.dataframe(sim_df, use_container_width=True, hide_index=True)
        else:
            st.caption("유사도 계산을 위한 월 데이터가 부족합니다(데모).")
