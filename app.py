# app.py
# AI Prioritization 기반 그룹 소매여신 리스크 모니터링 플랫폼 (Demo)
# - Login + RBAC
# - Data Management (upload/validate with company-level permission)
# - Monitoring
#   - Group Retail Risk Dashboard (existing Screen2 moved under Monitoring)
#   - Market/External Indicators (new)

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import os
import textwrap
from plotly.subplots import make_subplots
from typing import Optional


# =========================================================
# Page Config
# =========================================================
st.set_page_config(
    page_title="그룹 소매여신 리스크 모니터링 (Demo)",
    layout="wide",
)

# =========================================================
# Constants
# =========================================================
LOW_GRADE_MIN_CB = 6
VINTAGE_3M_MOB = 3
AMT_UNIT = 1e8  # 억

COMPANY_BAR_COLOR = {
    "전북은행": "#DD5B5F",
    "광주은행": "#1274BC",
    "JB우리캐피탈": "#62BA6F",
}

COMPANIES = ["JB금융지주", "전북은행", "광주은행", "JB우리캐피탈"]

# =========================================================
# Demo Accounts (Requirement #1)
# =========================================================
DEMO_USERS = {
    "JB금융지주": {
        "id": "725021",
        "pw": "JBGHold!2026",
        "role": "GROUP_ADMIN",
        "scope": ["전북은행", "광주은행", "JB우리캐피탈"],  # 관리 가능한 대상
    },
    "전북은행": {
        "id": "JBJBK001",
        "pw": "JBJBK!2026",
        "role": "SUBSIDIARY_USER",
        "scope": ["전북은행"],
    },
    "광주은행": {
        "id": "JBGJB001",
        "pw": "JBGJB!2026",
        "role": "SUBSIDIARY_USER",
        "scope": ["광주은행"],
    },
    "JB우리캐피탈": {
        "id": "24W00123",  # 24W00XXX format
        "pw": "JBWCI!2026",
        "role": "SUBSIDIARY_USER",
        "scope": ["JB우리캐피탈"],
    },
}

# =========================================================
# Templates (CSV Headers)
# =========================================================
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
    "자회사,상품구분,취급월,경과개월수,취급액,경과개월말시점미해제연체금액(30d+)\n"
)

REQUIRED_COLS = {
    "취급": ["자회사구분", "상품구분", "기준년월", "CB등급", "취급건수", "취급금액", "금액가중취급금리", "금액가중CB등급"],
    "건전성": ["자회사구분", "상품구분", "기준년월", "연체금액_30일이상", "당해상각금액", "월말잔액"],
    "전이율": ["BF_BASE_YM", "AF_BASE_YM", "채널구분", "BF_OVRD_TMCNT", "AF_OVRD_TMCNT", "BF_LOAN_PCPL_BAL"],
    "빈티지": ["자회사", "상품구분", "취급월", "경과개월수", "취급액", "경과개월말시점미해제연체금액(30d+)"],
}

# =========================================================
# Utils
# =========================================================
# =========================
# LLM Utils (Demo-safe)
# =========================
def fmt_amt(x):
    try:
        return f"{x/1e8:,.0f} 억원"
    except Exception:
        return "0 억원"

def fmt_pct(x, digits=2):
    try:
        return f"{x*100:.{digits}f}%"
    except Exception:
        return "0.00%"

def _get_secret(name: str, default: str = "") -> str:
    # streamlit secrets 우선, 없으면 환경변수
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return os.getenv(name, default)

def call_llm(prompt: str) -> str:
    """
    실제 LLM 연결 지점.
    - OPENAI_API_KEY 등 키가 있으면 여기서 API 호출 구현
    - 키가 없으면 데모용 템플릿 응답(Fallback)
    """
    api_key = _get_secret("OPENAI_API_KEY", "")
    provider = _get_secret("LLM_PROVIDER", "fallback").lower()

    # ✅ 데모 안전장치: 키가 없으면 fallback
    if (not api_key) or provider == "fallback":
        return fallback_llm_response(prompt)

    # TODO: 실제 API 호출 연결부
    # - 사내 LLM / Azure OpenAI / OpenAI 등 환경에 맞춰 구현
    # - 아래는 실패 방지를 위해 try/except를 권장
    try:
        # 예: requests로 호출하거나, 사내 SDK 호출
        # 여기서는 구현을 비워둠 (환경마다 다름)
        return fallback_llm_response(prompt)
    except Exception as e:
        return f"[LLM 호출 실패로 Fallback 사용]\n\n{fallback_llm_response(prompt)}"

def build_report_markdown(scope: str, ym: str, co: Optional[str] = None):
    """
    scope: "그룹" or "자회사"
    - 그룹/자회사 단위로 월간 요약 리포트(Markdown) 생성
    - 텍스트 요약은 LLM(또는 Fallback)으로 생성
    """
    # 우선순위 테이블(Top N)
    recs = []
    for _co in companies:
        for prd in products:
            ts2 = build_panel_timeseries(_co, prd)
            pr2 = prioritization_rules(ts2).iloc[-1]
            recs.append({
                "자회사": _co,
                "상품": prd,
                "위험단계": pr2.get("위험단계", "정상"),
                "PriorityScore": float(pr2.get("PriorityScore(0-100)", np.nan)),
                "Trigger": " / ".join([x for x, flag in [
                    ("하위등급", pr2.get("룰1_하위등급상승", False)),
                    ("3M빈티지", pr2.get("룰2_3M빈티지상승", False)),
                    ("금리", pr2.get("룰3_금리상승50bp", False)),
                ] if flag]) or "—"
            })
    rank = pd.DataFrame(recs).sort_values("PriorityScore", ascending=False).head(5)

    # KPI 요약
    if scope == "그룹":
        k = compute_kpis(orig, sound, trans, vintage, ym, co=None, prd=None)
        title = f"# 월간 리스크 리포트 (그룹) — {ym}\n"
    else:
        k = compute_kpis(orig, sound, trans, vintage, ym, co=co, prd=None)
        title = f"# 월간 리스크 리포트 ({co}) — {ym}\n"

    # LLM 요약 프롬프트
    prompt = textwrap.dedent(f"""
    당신은 금융지주 리스크관리팀 보고서 작성자입니다.
    아래 수치와 우선순위 Top 리스트를 바탕으로 3~5문장 요약을 작성하세요.
    과장 금지, 판단 보조 목적임을 마지막에 명시하세요.

    [범위] {scope} / {co if co else "전체"} / 기준월 {ym}

    [KPI]
    - 취급액: {k.get("취급액", 0.0):.0f}
    - 실질연체율(30+): {k.get("실질연체율(30+)", 0.0)*100:.2f} %
    - 신규연체발생률: {k.get("신규연체발생률", 0.0)*100:.2f} %
    - 3M빈티지: {k.get(f"3M빈티지(MOB={VINTAGE_3M_MOB})", 0.0)*100:.2f} %

    [Top Risk 후보(Top5)]
    {rank.to_string(index=False)}
    """).strip()

    summary = call_llm(prompt)

    md = []
    md.append(title)
    md.append("## 1. Executive Summary (LLM 생성)\n")
    md.append(summary + "\n")

    md.append("## 2. KPI 요약\n")
    md.append(f"- 취급액: {fmt_amt(k.get('취급액', 0.0))}\n")
    md.append(f"- 실질연체율(30+): {fmt_pct(k.get('실질연체율(30+)', 0.0))}\n")
    md.append(f"- 신규연체발생률: {fmt_pct(k.get('신규연체발생률', 0.0))}\n")
    md.append(f"- 3M빈티지(MOB={VINTAGE_3M_MOB}): {fmt_pct(k.get(f'3M빈티지(MOB={VINTAGE_3M_MOB})', 0.0))}\n")

    md.append("## 3. 우선 점검 대상 Top 5 (AI Prioritization)\n")
    md.append(rank.to_markdown(index=False) + "\n")

    md.append("## 4. 유의사항\n")
    md.append("※ 본 리포트의 AI 문장은 LLM 기반 분석 모듈을 통해 생성된 예시이며, 의사결정을 자동화하지 않습니다.\n")

    return "\n".join(md)

def fallback_llm_response(prompt: str) -> str:
    """
    프롬프트를 기반으로 'LLM이 생성한 것처럼 보이는' 데모용 문장을 생성.
    실제 LLM 연동 전에도 화면/리포트가 완성도 있게 동작하도록 함.
    """
    # prompt에서 핵심 키워드가 들어오면 그걸 그대로 활용하는 방식(간단)
    return (
        "본 AI 설명은 LLM 기반 분석 모듈을 통해 생성된 예시입니다.\n\n"
        "최근 6개월간 해당 상품은 하위등급 비중 및 3M 빈티지의 상승 패턴이 관측되었고, "
        "전월 대비 신규연체발생률의 증가폭 또한 그룹 평균 대비 높은 수준으로 나타났습니다.\n\n"
        "또한 본 상품은 그룹 신규연체발생금액에서 유의미한 비중을 차지하여, "
        "단기 리스크 점검 우선순위가 높은 대상으로 판단됩니다.\n\n"
        "※ 본 데모의 AI는 의사결정을 자동화하지 않으며, 리스크 관리자의 판단을 보조하기 위한 "
        "설명 제공 목적에 한정됩니다."
    )

def ym_list(end_ym: str, months: int = 12):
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

def _to_ym_str(x) -> str:
    return (
        str(x)
        .replace(".0", "")
        .replace("-", "")
        .replace("/", "")
        .strip()
    )

def severity_from_score(s: int) -> str:
    if s >= 3:
        return "경계"
    if s == 2:
        return "주의"
    if s == 1:
        return "관찰"
    return "정상"

def stage_badge(stage: str) -> str:
    return {
        "정상": "🟢 정상",
        "관찰": "🟡 관찰",
        "주의": "🟠 주의",
        "경계": "🔴 경계",
    }.get(stage, stage)

def stage_color(stage: str) -> str:
    return {
        "정상": "#2ecc71",
        "관찰": "#f1c40f",
        "주의": "#e67e22",
        "경계": "#e74c3c",
    }.get(stage, "#95a5a6")

def style_stage(v):
    return f"background-color: {stage_color(v)}; color: white; font-weight: 700;"

# =========================================================
# Auth / RBAC
# =========================================================
def is_logged_in() -> bool:
    return bool(st.session_state.get("auth", {}).get("logged_in", False))

def logout():
    st.session_state["auth"] = {"logged_in": False}
    st.rerun()

def login_ui():
    st.title("로그인")
    st.caption("※ 데모 로그인: 회사 선택 후 ID/PW를 입력하세요.")

    c1, c2 = st.columns([1, 1])
    with c1:
        company = st.selectbox("회사", COMPANIES, index=0)
    with c2:
        st.write("")  # spacing

    uid = st.text_input("ID", value="", placeholder="예: 725021", key="login_id")
    pw = st.text_input("PW", value="", type="password", placeholder="비밀번호", key="login_pw")

    if st.button("로그인", type="primary"):
        acct = DEMO_USERS.get(company)
        if not acct:
            st.error("계정 설정이 없습니다.")
            return

        if uid == acct["id"] and pw == acct["pw"]:
            st.session_state["auth"] = {
                "logged_in": True,
                "company": company,
                "id": uid,
                "role": acct["role"],
                "scope": acct["scope"],
            }
            st.success("로그인 성공")
            st.rerun()
        else:
            st.error("ID 또는 PW가 올바르지 않습니다.")

def require_login():
    if not is_logged_in():
        login_ui()
        st.stop()

def get_auth():
    return st.session_state.get("auth", {})

def can_manage_company(target_company: str) -> bool:
    auth = get_auth()
    scope = auth.get("scope", [])
    return target_company in scope

# =========================================================
# Synthetic Data Generator (Demo)
# =========================================================
def generate_demo_data(seed=42, end_ym="202512", n_months=12):
    rng = np.random.default_rng(seed)

    companies = ["전북은행", "광주은행", "JB우리캐피탈"]
    products = ["내국인 비대면 신용대출", "자동차담보대출", "외국인 대출"]
    channels = ["비대면", "대면"]
    seg_job = ["직장인", "자영업", "프리랜서", "기타"]
    seg_age = ["20대", "30대", "40대", "50대+"]
    repay = ["원리금균등", "만기일시", "원금균등"]
    cb_bins = list(range(1, 11))

    yms = ym_list(end_ym, n_months)

    # Origination
    rows = []
    for ym in yms:
        for co in companies:
            for prd in products:
                for ch in channels:
                    base_amt = rng.uniform(50, 400) * 1e8
                    weights = rng.dirichlet(np.ones(len(cb_bins)))
                    for cb, w in zip(cb_bins, weights):
                        amt = base_amt * w
                        cnt = max(1, int(amt / rng.uniform(2e7, 1.2e8)))
                        base_rate = rng.normal(6.5, 0.7)
                        spread = (cb - 1) * rng.uniform(0.12, 0.25)
                        rate = np.clip(base_rate + spread + (0.35 if ch == "비대면" else 0.0), 2.0, 20.0)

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
                            "금액가중기준금리": amt * (base_rate_component / 100.0),
                            "금액가중가산금리": amt * (add_rate_component / 100.0),
                            "금액가중취급금리": amt * (rate / 100.0),
                            "금액가중CB등급": amt * cb,
                            "금액가중비대면특화등급": amt * int(np.clip(cb + rng.integers(-1, 2), 1, 10)),
                        })
    orig = pd.DataFrame(rows)

    # Soundness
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
                    "당해상각금액": chargeoff_m,
                    "일년상각액": chargeoff_m * rng.uniform(8, 16),
                    "월말잔액": eop_bal,
                    "중도상환금액": eop_bal * rng.uniform(0.01, 0.08),
                    "일년상매각금액": selloff_12m,
                    "일년상매각연체금액": selloff_dq_12m,
                })
    sound = pd.DataFrame(rows)

    # Transition
    rows = []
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
                                "BF_LOAN_PCPL_BAL": amt,
                                "AF_LOAN_PCPL_BAL": np.nan,
                            })
    trans = pd.DataFrame(rows)

    # Vintage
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

def generate_market_external(seed=11, end_ym="202512", n_months=12):
    """Demo: 업권별 월간 시장지표(취급/연체/금리)."""
    rng = np.random.default_rng(seed)
    yms = ym_list(end_ym, n_months)
    sectors = ["시중은행", "지방은행", "카드", "캐피탈", "인뱅", "저축은행"]

    rows = []
    for ym_idx, ym in enumerate(yms):
        t = ym_idx / max(1, len(yms) - 1)
        for s in sectors:
            # 공통 시즌성
            base_rate = 4.0 + 1.3 * np.sin(2 * np.pi * t) + rng.normal(0, 0.15)
            base_dq = 1.1 + 0.55 * np.cos(2 * np.pi * t) + rng.normal(0, 0.08)
            base_org = 900 + 170 * np.sin(2 * np.pi * t + 0.6) + rng.normal(0, 45)

            # 업권별 레벨 조정(데모)
            if s == "시중은행":
                base_org += 220
            elif s == "지방은행":
                base_org -= 120
                base_dq += 0.15
            elif s == "카드":
                base_rate += 0.6
                base_org += 140
            elif s == "캐피탈":
                base_rate += 1.1
                base_dq += 0.35
                base_org += 90
            elif s == "인뱅":
                base_rate += 0.2
                base_org += 40
            elif s == "저축은행":
                base_rate += 2.2
                base_dq += 0.9
                base_org -= 80

            rows.append({
                "기준년월": ym,
                "업권": s,
                "업권평균금리(%)": float(np.clip(base_rate, 2.0, 18.0)),
                "업권연체율(%)": float(np.clip(base_dq, 0.2, 12.0)),
                "업권취급(억)": float(np.clip(base_org, 200, 4000)),
            })

    return pd.DataFrame(rows)
    
def generate_credit_relief_external(seed=2026, end_ym="202512", n_months=12):
    """Demo: 신용구제(채무조정/상환유예 등) 업권별 현황(월별)."""
    rng = np.random.default_rng(seed)
    sectors = ["시중은행", "지방은행", "카드", "캐피탈", "인뱅", "저축은행"]
    yms = ym_list(end_ym, n_months)

    rows = []
    for ym in yms:
        for s in sectors:
            # 업권별 규모/변동성 차등(데모)
            base_cnt = {
                "시중은행": 2200,
                "지방은행": 900,
                "카드": 1400,
                "캐피탈": 700,
                "인뱅": 650,
                "저축은행": 1100,
            }[s]
            base_amt = {
                "시중은행": 520,
                "지방은행": 190,
                "카드": 230,
                "캐피탈": 160,
                "인뱅": 120,
                "저축은행": 210,
            }[s]  # 억

            season = 1.0 + 0.08*np.sin((int(ym[-2:]) / 12.0) * np.pi*2)
            shock = rng.normal(0.0, 0.06)

            cnt = int(np.clip(base_cnt * season * (1.0 + shock), 50, 6000))
            amt = float(np.clip(base_amt * season * (1.0 + shock), 10, 2000))

            rows.append({
                "기준년월": ym,
                "업권": s,
                "신용구제건수": cnt,
                "신용구제금액(억)": amt,
            })
    return pd.DataFrame(rows)



# =========================================================
# Data Store in Session
# =========================================================
if "data" not in st.session_state:
    orig, sound, trans, vintage, yms, companies, products = generate_demo_data()
    market = generate_market_external(end_ym=yms[-1], n_months=len(yms))
    credit_relief = generate_credit_relief_external(end_ym=yms[-1], n_months=len(yms))
    st.session_state.data = {
        "orig": orig,
        "sound": sound,
        "trans": trans,
        "vintage": vintage,
        "yms": yms,
        "companies": companies,
        "products": products,
        "market": market,
        "credit_relief": credit_relief,
    }

data = st.session_state.data
orig = data["orig"]
sound = data["sound"]
trans = data["trans"]
vintage = data["vintage"]
yms = data["yms"]
companies = data["companies"]
products = data["products"]
market = data["market"]
credit_relief = data["credit_relief"]

# =========================================================
# KPI / Rules
# =========================================================
def compute_kpis(orig_df, sound_df, trans_df, vintage_df, ym, co=None, prd=None):
    o = orig_df[orig_df["기준년월"] == ym].copy()
    s = sound_df[sound_df["기준년월"] == ym].copy()

    if co:
        o = o[o["자회사구분"] == co]
        s = s[s["자회사구분"] == co]
    if prd:
        o = o[o["상품구분"] == prd]
        s = s[s["상품구분"] == prd]

    orig_amt = o["취급금액"].sum()
    wavg_rate = safe_div(o["금액가중취급금리"].sum(), orig_amt) * 100.0 if orig_amt else 0.0
    wavg_cb = safe_div(o["금액가중CB등급"].sum(), orig_amt) if orig_amt else 0.0

    low_amt = o.loc[o["CB등급"] >= LOW_GRADE_MIN_CB, "취급금액"].sum()
    low_share = safe_div(low_amt, orig_amt)

    dq30 = s["연체금액_30일이상"].sum()
    chargeoff = s["당해상각금액"].sum()
    real_dq = max(0.0, dq30 - chargeoff)
    eop = s["월말잔액"].sum()
    real_dq_rate = safe_div(real_dq, eop)

    t = trans_df[trans_df["AF_BASE_YM"] == ym].copy()
    if co:
        t = t[t["자회사구분"] == co]
    if prd:
        t = t[t["상품구분"] == prd]

    base_exposure = t.loc[t["BF_OVRD_TMCNT"].eq(0), "BF_LOAN_PCPL_BAL"].sum()
    newdq_amt = t.loc[t["BF_OVRD_TMCNT"].eq(0) & (t["AF_OVRD_TMCNT"] >= 1), "BF_LOAN_PCPL_BAL"].sum()
    newdq_rate = safe_div(newdq_amt, base_exposure)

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

def build_explain_prompt(context: dict) -> str:
    """
    LLM 입력 prompt를 표준화.
    context에는 수치/룰/비교 결과가 들어옴.
    """
    return textwrap.dedent(f"""
    당신은 금융지주 리스크관리팀 분석가입니다.
    아래 데이터에 기반하여 '점검 우선순위가 높은 이유'를 한국어로 3문단 이내로 작성하세요.
    반드시 마지막 문단에 '판단 보조 목적' 문구를 포함하세요.

    [대상]
    - 자회사: {context.get("co")}
    - 상품: {context.get("prd")}
    - 기준월: {context.get("ym")}

    [최근 6개월 추세(규칙 기반)]
    - 룰1(하위등급비중 상승추세) 발동: {context.get("rule_low")}
    - 룰2(3M빈티지 상승추세) 발동: {context.get("rule_vintage")}
    - 룰3(금리 50bp↑) 발동: {context.get("rule_rate")}
    - 하위등급비중 MoM(당월): {context.get("low_mom_pp"):+.2f} %p
    - 3M빈티지 MoM(당월): {context.get("v_mom_pp"):+.2f} %p
    - 금리 vs 6M 평균: {context.get("rate_vs6m_bp"):+.0f} bp

    [건전성(당월 vs 전월)]
    - 신규연체발생률 MoM(대상): {context.get("newdq_mom_pp"):+.2f} %p
    - 신규연체발생률 MoM(그룹): {context.get("grp_newdq_mom_pp"):+.2f} %p

    [영향도/기여]
    - 신규연체발생금액(대상): {context.get("newdq_amt_uk"):.0f} (원 단위)
    - 신규연체발생금액(그룹): {context.get("grp_newdq_amt_uk"):.0f} (원 단위)
    - 그룹 내 신규연체발생금액 비중: {context.get("newdq_share_pct"):.1f} %

    출력 형식:
    - 보고서 문체
    - 과장 금지
    - 수치 기반으로 논리적으로 작성
    """).strip()

def get_llm_context_for_detail(sel_co: str, sel_prd: str, sel_ym: str):
    """
    지표 상세 화면에서 LLM 설명 생성을 위한 수치 컨텍스트를 계산.
    - 대상(자회사×상품) vs 그룹 비교
    - 룰/근거/기여도 포함
    """
    # 대상 time-series
    ts = build_panel_timeseries(sel_co, sel_prd)
    pr = prioritization_rules(ts)
    cur = pr.iloc[-1]

    # 그룹 time-series (같은 상품, co=None)
    ts_g = build_panel_timeseries(None, sel_prd)
    pr_g = prioritization_rules(ts_g)
    cur_g = pr_g.iloc[-1]

    # 신규연체발생률 MoM(%p): pr의 신규연체발생률은 ratio(0~1)
    # build_panel_timeseries 결과에서 직접 diff 쓰는 것이 안정적
    def _mom_pp(df, col):
        if df is None or df.empty or len(df) < 2:
            return 0.0
        return (float(df[col].iloc[-1]) - float(df[col].iloc[-2])) * 100

    newdq_mom_pp = _mom_pp(ts, "신규연체발생률")
    grp_newdq_mom_pp = _mom_pp(ts_g, "신규연체발생률")

    # 기여도(당월 신규연체발생금액)
    k_co = compute_kpis(orig, sound, trans, vintage, sel_ym, co=sel_co, prd=sel_prd)
    k_grp = compute_kpis(orig, sound, trans, vintage, sel_ym, co=None, prd=sel_prd)

    newdq_amt = float(k_co.get("신규연체발생금액", 0.0))
    grp_newdq_amt = float(k_grp.get("신규연체발생금액", 0.0))
    share_pct = (newdq_amt / grp_newdq_amt * 100.0) if grp_newdq_amt > 0 else 0.0

    ctx = {
        "co": sel_co,
        "prd": sel_prd,
        "ym": sel_ym,
        "rule_low": bool(cur.get("룰1_하위등급상승", False)),
        "rule_vintage": bool(cur.get("룰2_3M빈티지상승", False)),
        "rule_rate": bool(cur.get("룰3_금리상승50bp", False)),
        "low_mom_pp": float(cur.get("하위등급비중_MoM_pp", 0.0)),
        "v_mom_pp": float(cur.get("3M빈티지_MoM_pp", 0.0)),
        "rate_vs6m_bp": float(cur.get("금리_vs6m_bp", 0.0)) if np.isfinite(cur.get("금리_vs6m_bp", 0.0)) else 0.0,
        "newdq_mom_pp": float(newdq_mom_pp),
        "grp_newdq_mom_pp": float(grp_newdq_mom_pp),
        "newdq_amt_uk": newdq_amt,
        "grp_newdq_amt_uk": grp_newdq_amt,
        "newdq_share_pct": float(share_pct),
    }
    return ctx

def build_panel_timeseries(co, prd):
    recs = []
    for ym in yms:
        k = compute_kpis(orig, sound, trans, vintage, ym, co=co, prd=prd)
        k["기준년월"] = ym
        recs.append(k)
    return pd.DataFrame(recs).sort_values("기준년월")

def prioritization_rules(ts_df: pd.DataFrame):
    df = ts_df.copy().reset_index(drop=True)
    low_col = f"하위등급비중(CB≥{LOW_GRADE_MIN_CB})"
    v3_col = f"3M빈티지(MOB={VINTAGE_3M_MOB})"

    df["하위등급비중_MoM_pp"] = df[low_col].diff() * 100
    df["3M빈티지_MoM_pp"] = df[v3_col].diff() * 100
    df["금리_vs6m_bp"] = (df["취급가중금리(%)"] - df["취급가중금리(%)"].rolling(6).mean()) * 100

    df["하위등급_6m_inc_cnt"] = df["하위등급비중_MoM_pp"].gt(0).rolling(6).sum()
    df["빈티지_6m_inc_cnt"] = df["3M빈티지_MoM_pp"].gt(0).rolling(6).sum()

    df["룰1_하위등급상승"] = df["하위등급_6m_inc_cnt"] >= 4
    df["룰2_3M빈티지상승"] = df["빈티지_6m_inc_cnt"] >= 5
    df["룰3_금리상승50bp"] = df["금리_vs6m_bp"] >= 50

    df["RiskScore(0-3)"] = df[["룰1_하위등급상승", "룰2_3M빈티지상승", "룰3_금리상승50bp"]].sum(axis=1)

    def norm(x):
        if x.max() == x.min():
            return 0.0
        return (x - x.min()) / (x.max() - x.min())

    df["impact"] = 0.6 * norm(df["취급액"]) + 0.4 * norm(df["실질연체금액(30+)"])
    df["PriorityScore(0-100)"] = (df["RiskScore(0-3)"] / 3.0 * 65 + df["impact"] * 35).round(1)
    df["위험단계"] = df["RiskScore(0-3)"].astype(int).apply(severity_from_score)
    return df


# =========================
# AI Prioritization helpers
# =========================
COMPANY_TO_SECTOR = {
    "전북은행": "지방은행",
    "광주은행": "지방은행",
    "JB우리캐피탈": "캐피탈",
    "JB금융지주": "지방은행",  # 데모용 매핑(지주 시점은 그룹 관점)
}

def _z_anomaly_score(ts_df, ym, window=12):
    """간단한 다변량 z-score 기반 이상탐지 점수(0~1).
    - ym: 평가 기준년월
    - window: 과거 몇 개월로 평균/표준편차 계산할지
    return: (score0to1, debug_dict)
    """
    if ts_df is None or ts_df.empty:
        return 0.0, {}

    df = ts_df.copy()
    df["YM"] = df["기준년월"].astype(str)
    df = df.sort_values("YM").reset_index(drop=True)

    if ym not in df["YM"].values:
        return 0.0, {}

    i = df.index[df["YM"] == ym][0]
    if i < 2:
        return 0.0, {}

    hist = df.iloc[max(0, i - window):i].copy()
    cur = df.iloc[i].copy()
    if len(hist) < 6:
        return 0.0, {}

    low_col = [c for c in df.columns if "하위등급비중" in c]
    v3_col = [c for c in df.columns if "3M빈티지" in c]
    low_col = low_col[0] if low_col else None
    v3_col = v3_col[0] if v3_col else None

    feat_pairs = []
    if low_col: feat_pairs.append(("low_share", low_col))
    if v3_col:  feat_pairs.append(("vintage_3m", v3_col))
    feat_pairs += [
        ("wavg_rate", "취급가중금리(%)"),
        ("real_dq_rate", "실질연체율(30+)"),
        ("newdq_rate", "신규연체발생률"),
    ]

    z_pos = []
    dbg = {}
    for k, col in feat_pairs:
        if col not in df.columns:
            continue
        h = pd.to_numeric(hist[col], errors="coerce")
        c = float(pd.to_numeric(cur[col], errors="coerce"))
        mu = float(np.nanmean(h))
        sd = float(np.nanstd(h))
        if not np.isfinite(mu) or not np.isfinite(sd) or sd <= 1e-12 or not np.isfinite(c):
            continue
        z = (c - mu) / sd
        zp = max(0.0, z)  # 악화(상승)만 점수화
        z_pos.append(zp)
        dbg[k] = {"cur": c, "mean": mu, "std": sd, "z": z}

    if not z_pos:
        return 0.0, dbg

    raw = float(np.sqrt(np.mean(np.square(z_pos))))
    score = float(np.clip(raw / 3.0, 0.0, 1.0))
    dbg["raw"] = raw
    return score, dbg

def _external_gap_score(ts_df, ym, market_df, sector):
    """업권 대비 초과 악화 점수(0~1). 금리/연체 MoM의 (우리-업권) 양(+) 방향만 반영."""
    if ts_df is None or ts_df.empty or market_df is None or market_df.empty:
        return 0.0, {}

    df = ts_df.copy()
    df["YM"] = df["기준년월"].astype(str)
    df = df.sort_values("YM").reset_index(drop=True)
    if ym not in df["YM"].values:
        return 0.0, {}

    i = df.index[df["YM"] == ym][0]
    if i < 1:
        return 0.0, {}
    cur = df.iloc[i]
    prev = df.iloc[i - 1]

    m = market_df.copy()
    m["YM"] = m["기준년월"].astype(str)
    m = m[m["업권"] == sector].sort_values("YM")
    if ym not in m["YM"].values:
        return 0.0, {}
    m_cur = m[m["YM"] == ym].iloc[0]
    m_prev = m[m["YM"] < ym].tail(1)
    if m_prev.empty:
        return 0.0, {}
    m_prev = m_prev.iloc[0]

    our_rate_mom = float(cur.get("취급가중금리(%)", np.nan)) - float(prev.get("취급가중금리(%)", np.nan))
    sec_rate_mom = float(m_cur.get("업권평균금리(%)", np.nan)) - float(m_prev.get("업권평균금리(%)", np.nan))

    our_dq_mom = float(cur.get("실질연체율(30+)", np.nan)) * 100 - float(prev.get("실질연체율(30+)", np.nan)) * 100
    sec_dq_mom = float(m_cur.get("업권연체율(%)", np.nan)) - float(m_prev.get("업권연체율(%)", np.nan))

    gap_rate = our_rate_mom - sec_rate_mom
    gap_dq = our_dq_mom - sec_dq_mom

    rate_s = max(0.0, gap_rate) / 0.50
    dq_s = max(0.0, gap_dq) / 0.20

    raw = 0.55 * rate_s + 0.45 * dq_s
    score = float(np.clip(raw / 3.0, 0.0, 1.0))
    dbg = {
        "gap_rate_pp": gap_rate,
        "gap_dq_pp": gap_dq,
        "raw": raw,
    }
    return score, dbg

def _minmax_norm(series):
    s = pd.to_numeric(series, errors="coerce")
    if s.max() == s.min():
        return pd.Series([0.0] * len(s), index=s.index)
    return (s - s.min()) / (s.max() - s.min())

def score_priority_components(rule_score, anomaly_score, external_score, impact_score,
                             w_rule=0.35, w_anom=0.25, w_ext=0.20, w_imp=0.20):
    score = (w_rule * rule_score + w_anom * anomaly_score + w_ext * external_score + w_imp * impact_score) * 100.0
    return float(np.clip(score, 0.0, 100.0))

def make_prior_explain_text(row):
    parts = []
    if row.get("Trigger") and row["Trigger"] != "—":
        parts.append(f"룰 트리거: {row['Trigger']}")
    if np.isfinite(row.get("AnomalyScore", np.nan)):
        parts.append(f"이상탐지: {row['AnomalyScore']:.2f}")
    if np.isfinite(row.get("ExternalGapScore", np.nan)):
        parts.append(f"업권갭: {row['ExternalGapScore']:.2f}")
    parts.append(f"Impact: {row.get('ImpactScore', 0):.2f}")
    return " / ".join(parts)

# =========================================================
# Validation
# =========================================================
def validate_df(df: pd.DataFrame, kind: str):
    errors, warnings = [], []
    req = REQUIRED_COLS.get(kind, [])
    missing = [c for c in req if c not in df.columns]
    if missing:
        errors.append(f"필수 컬럼 누락: {missing}")

    for col in ["기준년월", "BF_BASE_YM", "AF_BASE_YM", "취급월"]:
        if col in df.columns:
            bad = df[col].astype(str).str.fullmatch(r"\d{6}").fillna(False).eq(False).sum()
            if bad > 0:
                warnings.append(f"{col} 형식(YYYYMM) 의심 데이터 {bad}건")

    if "취급금액" in df.columns and (df["취급금액"] < 0).any():
        errors.append("취급금액 음수 존재")
    if "월말잔액" in df.columns and (df["월말잔액"] < 0).any():
        errors.append("월말잔액 음수 존재")
    if "BF_LOAN_PCPL_BAL" in df.columns and (df["BF_LOAN_PCPL_BAL"] < 0).any():
        errors.append("BF_LOAN_PCPL_BAL 음수 존재")

    if "BF_OVRD_TMCNT" in df.columns:
        bad = ~df["BF_OVRD_TMCNT"].isin([0, 1, 2, 3, 4])
        if bad.any():
            warnings.append(f"BF_OVRD_TMCNT 0~4 범위 외 {bad.sum()}건")
    if "AF_OVRD_TMCNT" in df.columns:
        bad = ~df["AF_OVRD_TMCNT"].isin([0, 1, 2, 3, 4])
        if bad.any():
            warnings.append(f"AF_OVRD_TMCNT 0~4 범위 외 {bad.sum()}건")

    if kind == "취급" and "CB등급" in df.columns:
        if df["CB등급"].min() < 1 or df["CB등급"].max() > 10:
            warnings.append("CB등급이 1~10 범위를 벗어나는 값이 있습니다(확인 필요).")

    return errors, warnings

# =========================================================
# Charts (Reuse existing logic, simplified)
# =========================================================
def render_mom_block(ts: pd.DataFrame, ym_col: str = "기준년월", context_key: str = "GROUP"):
    """
    ts: build_panel_timeseries() 결과(월별 한 행) 또는 월별 집계 DF
    - 당월 vs 전월 주요지표 MoM 비교 블록 + '변동사유' 입력/표시
    - context_key: (자회사/상품/그룹 등) 화면 컨텍스트를 구분하는 키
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

    # -----------------------
    # session_state 저장소 준비
    # -----------------------
    # 화면 컨텍스트별로 사유를 따로 저장
    reason_store_key = f"mom_reasons::{context_key}"
    if reason_store_key not in st.session_state:
        st.session_state[reason_store_key] = {}  # {metric_key: reason_text}

    # 현재 어떤 지표를 편집 중인지
    edit_key = f"mom_reason_editing::{context_key}"
    if edit_key not in st.session_state:
        st.session_state[edit_key] = None  # metric_key

    reasons = st.session_state[reason_store_key]

    # -----------------------
    # 지표 렌더 헬퍼
    # -----------------------
    def _metric_with_reason(col, metric_key, label, value_str, delta_str, summary_prefix):
        """
        summary_prefix 예: "취급액(전월비 +334억)" 처럼 요약에 쓰일 프리픽스
        """
        col.metric(label, value_str, delta=delta_str)

        b1, b2 = col.columns([1, 1])
        if b1.button("사유 입력", key=f"btn_reason::{context_key}::{metric_key}"):
            st.session_state[edit_key] = metric_key

        if b2.button("사유 삭제", key=f"btn_reason_del::{context_key}::{metric_key}"):
            if metric_key in reasons:
                reasons.pop(metric_key, None)
                st.session_state[reason_store_key] = reasons
            # 삭제한 항목이 편집 중이면 편집 상태도 해제
            if st.session_state[edit_key] == metric_key:
                st.session_state[edit_key] = None

        # 요약에 필요한 프리픽스는 반환
        return (metric_key, summary_prefix)

    # -----------------------
    # 상단 4개(취급 파트)
    # -----------------------
    summary_meta = []  # [(metric_key, summary_prefix)]

    c1, c2, c3, c4 = st.columns(4)

    # 1) 취급액 (억)
    if "취급액" in df.columns:
        cur_v = float(cur["취급액"]) / 1e8
        prev_v = float(prev["취급액"]) / 1e8
        delta_v = cur_v - prev_v
        summary_meta.append(
            _metric_with_reason(
                c1,
                "orig_amt",
                "취급액(억)",
                f"{cur_v:,.0f}",
                f"{delta_v:+,.0f}",
                f"취급액(전월비 {delta_v:+,.0f}억)"
            )
        )

    # 2) 취급가중금리(%)
    if "취급가중금리(%)" in df.columns:
        cur_v = float(cur["취급가중금리(%)"])
        prev_v = float(prev["취급가중금리(%)"])
        delta_v = cur_v - prev_v
        summary_meta.append(
            _metric_with_reason(
                c2,
                "wavg_rate",
                "취급가중금리(%)",
                f"{cur_v:.2f}",
                f"{delta_v:+.2f}",
                f"취급가중금리(전월비 {delta_v:+.2f}%p)"
            )
        )

    # 3) 하위등급비중(%)
    low_cols = [c for c in df.columns if "하위등급비중" in c]
    if low_cols:
        colname = low_cols[0]
        cur_v = float(cur[colname]) * 100
        prev_v = float(prev[colname]) * 100
        delta_v = cur_v - prev_v
        summary_meta.append(
            _metric_with_reason(
                c3,
                "low_share",
                "하위등급비중(%)",
                f"{cur_v:.2f}",
                f"{delta_v:+.2f} %p",
                f"하위등급비중(전월비 {delta_v:+.2f}%p)"
            )
        )

    # 4) 3M빈티지(%)
    v_cols = [c for c in df.columns if "3M빈티지" in c]
    if v_cols:
        colname = v_cols[0]
        cur_v = float(cur[colname]) * 100
        prev_v = float(prev[colname]) * 100
        delta_v = cur_v - prev_v
        summary_meta.append(
            _metric_with_reason(
                c4,
                "vintage_3m",
                "3M빈티지(%)",
                f"{cur_v:.2f}",
                f"{delta_v:+.2f} %p",
                f"3M빈티지(전월비 {delta_v:+.2f}%p)"
            )
        )

    # -----------------------
    # 하단 4개(건전성 파트)
    # -----------------------
    c5, c6, c7, c8 = st.columns(4)

    # 5) 실질연체율(30+)(%)
    if "실질연체율(30+)" in df.columns:
        cur_v = float(cur["실질연체율(30+)"]) * 100
        prev_v = float(prev["실질연체율(30+)"]) * 100
        delta_v = cur_v - prev_v
        summary_meta.append(
            _metric_with_reason(
                c5,
                "real_dq_rate",
                "실질연체율(30+)(%)",
                f"{cur_v:.2f}",
                f"{delta_v:+.2f} %p",
                f"실질연체율(30+)(전월비 {delta_v:+.2f}%p)"
            )
        )

    # 6) 실질연체금액(30+)(억)
    if "실질연체금액(30+)" in df.columns:
        cur_v = float(cur["실질연체금액(30+)"]) / 1e8
        prev_v = float(prev["실질연체금액(30+)"]) / 1e8
        delta_v = cur_v - prev_v
        summary_meta.append(
            _metric_with_reason(
                c6,
                "real_dq_amt",
                "실질연체금액(30+)(억)",
                f"{cur_v:,.0f}",
                f"{delta_v:+,.0f}",
                f"실질연체금액(30+)(전월비 {delta_v:+,.0f}억)"
            )
        )

    # 7) 신규연체발생률(%)
    if "신규연체발생률" in df.columns:
        cur_rate = min(max(float(cur["신규연체발생률"]), 0.0), 0.015)
        prev_rate = min(max(float(prev["신규연체발생률"]), 0.0), 0.015)
        cur_v = cur_rate * 100
        prev_v = prev_rate * 100
        delta_v = cur_v - prev_v
        summary_meta.append(
            _metric_with_reason(
                c7,
                "newdq_rate",
                "신규연체발생률(%)",
                f"{cur_v:.2f}",
                f"{delta_v:+.2f} %p",
                f"신규연체발생률(전월비 {delta_v:+.2f}%p)"
            )
        )

    # 8) 신규연체발생금액(억)
    if "신규연체발생금액" in df.columns:
        cur_v = float(cur["신규연체발생금액"]) / 1e8
        prev_v = float(prev["신규연체발생금액"]) / 1e8
        delta_v = cur_v - prev_v
        summary_meta.append(
            _metric_with_reason(
                c8,
                "newdq_amt",
                "신규연체발생금액(억)",
                f"{cur_v:,.0f}",
                f"{delta_v:+,.0f}",
                f"신규연체발생금액(전월비 {delta_v:+,.0f}억)"
            )
        )

    # -----------------------
    # (추가) 변동 사유 입력 UI
    # -----------------------
    st.divider()
    st.markdown("#### 📝 변동 사유 입력")

    editing = st.session_state[edit_key]
    if editing:
        # 편집 중인 지표 라벨 찾기
        key_to_label = {
            "orig_amt": "취급액(억)",
            "wavg_rate": "취급가중금리(%)",
            "low_share": "하위등급비중(%)",
            "vintage_3m": "3M빈티지(%)",
            "real_dq_rate": "실질연체율(30+)(%)",
            "real_dq_amt": "실질연체금액(30+)(억)",
            "newdq_rate": "신규연체발생률(%)",
            "newdq_amt": "신규연체발생금액(억)",
        }
        st.caption(f"선택 지표: **{key_to_label.get(editing, editing)}**")

        default_txt = reasons.get(editing, "")
        txt = st.text_area(
            "변동사유 입력",
            value=default_txt,
            height=80,
            key=f"txt_reason::{context_key}::{editing}",
            placeholder="예: 연말 풍선효과, 프로모션 확대, 심사 기준 변경 등"
        )
        # 저장
        reasons[editing] = txt.strip()
        st.session_state[reason_store_key] = reasons

        if st.button("입력 닫기", key=f"btn_reason_close::{context_key}"):
            st.session_state[edit_key] = None

    else:
        st.caption("위 지표 카드의 '사유 입력' 버튼을 눌러 사유를 작성하세요.")

    # -----------------------
    # (추가) MoM 블록과 다음 블록 사이에 요약 출력
    # -----------------------
    # 사유가 있는 항목만 출력
    summary_lines = []
    meta_map = dict(summary_meta)  # metric_key -> summary_prefix

    for mkey, reason in reasons.items():
        r = (reason or "").strip()
        if not r:
            continue
        prefix = meta_map.get(mkey, mkey)
        summary_lines.append(f"- **{prefix}**: {r}")

    if summary_lines:
        st.markdown("#### ✅ 변동 사유 요약")
        st.markdown("\n".join(summary_lines))

def _agg_origination_monthly(orig_df: pd.DataFrame, product: str, yms: list[str]):
    df = orig_df[orig_df["상품구분"] == product].copy()
    g = df.groupby(["기준년월", "자회사구분"], as_index=False).agg(
        취급액=("취급금액", "sum"),
        금액가중취급금리=("금액가중취급금리", "sum"),
        금액가중CB등급=("금액가중CB등급", "sum"),
    )
    g["취급가중금리(%)"] = np.where(g["취급액"] > 0, (g["금액가중취급금리"] / g["취급액"]) * 100.0, np.nan)
    g["취급가중CB"] = np.where(g["취급액"] > 0, (g["금액가중CB등급"] / g["취급액"]), np.nan)
    g["기준년월"] = pd.Categorical(g["기준년월"], categories=yms, ordered=True)
    return g.sort_values(["기준년월", "자회사구분"])

def make_origination_chart(orig_df: pd.DataFrame, product: str, yms: list[str], companies: list[str]):
    g = _agg_origination_monthly(orig_df, product, yms).copy()
    g["YM"] = g["기준년월"].astype(str).map(_to_ym_str)
    g["YM_LABEL"] = g["YM"].str.slice(2, 4) + "." + g["YM"].str.slice(4, 6)

    yms_norm = [ _to_ym_str(x) for x in yms ]
    yms_label = [s[2:4] + "." + s[4:6] for s in yms_norm]

    g = g.groupby(["YM", "YM_LABEL", "자회사구분"], as_index=False).agg(
        취급액=("취급액", "sum"),
        금리=("취급가중금리(%)", "mean"),
        CB=("취급가중CB", "mean"),
    )
    g["YM"] = pd.Categorical(g["YM"], categories=yms_norm, ordered=True)
    g = g.sort_values(["자회사구분", "YM"])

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

        fig.add_trace(
            go.Bar(
                x=d["YM_LABEL"], y=d["취급액"]/1e8,
                name="취급액(억)" if i == 1 else None,
                opacity=0.85, showlegend=(i == 1),
                marker_color=COMPANY_BAR_COLOR.get(co, "#888888"),
            ),
            row=i, col=1, secondary_y=False
        )
        fig.add_trace(
            go.Scatter(
                x=d["YM_LABEL"], y=d["금리"],
                mode="lines+markers",
                name="금리(%)" if i == 1 else None,
                showlegend=(i == 1),
                line=dict(width=2, color=COMPANY_BAR_COLOR.get(co, "#888888")),
                marker=dict(symbol="circle", size=8, color="white", line=dict(color="black", width=1.5)),
            ),
            row=i, col=1, secondary_y=True
        )
        fig.add_trace(
            go.Scatter(
                x=d["YM_LABEL"], y=d["CB"],
                mode="lines+markers",
                name="CB등급" if i == 1 else None,
                showlegend=(i == 1),
                line=dict(dash="dot"),
                marker=dict(symbol="triangle-up", color="black"),
            ),
            row=i, col=1, secondary_y=True
        )

        fig.update_yaxes(title_text="취급액(억)" if i == 1 else "", tickformat=",.0f", row=i, col=1, secondary_y=False)
        fig.update_yaxes(title_text="금리/CB" if i == 1 else "", tickformat=".2f", row=i, col=1, secondary_y=True)

    fig.update_xaxes(type="category", categoryorder="array", categoryarray=yms_label)
    fig.update_layout(
        title=dict(text=product, x=0.0, xanchor="left", y=0.98, yanchor="top", font=dict(size=20)),
        legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02),
        margin=dict(l=40, r=140, t=80, b=40),
        height=900,
    )
    return fig

def _agg_soundness_monthly(sound_df: pd.DataFrame, trans_df: pd.DataFrame, product: str, yms: list[str]):
    s = sound_df[sound_df["상품구분"] == product].copy()
    s = s.groupby(["기준년월", "자회사구분"], as_index=False).agg(
        연체30=("연체금액_30일이상", "sum"),
        당해상각=("당해상각금액", "sum"),
        월말잔액=("월말잔액", "sum"),
    )
    s["실질연체금액(30+)"] = (s["연체30"] - s["당해상각"]).clip(lower=0)
    s["실질연체율(30+)"] = np.where(s["월말잔액"] > 0, s["실질연체금액(30+)"] / s["월말잔액"], np.nan)

    t = trans_df[trans_df["상품구분"] == product].copy()
    base = t[t["BF_OVRD_TMCNT"].eq(0)].groupby(["AF_BASE_YM", "자회사구분"], as_index=False).agg(
        BF0잔액=("BF_LOAN_PCPL_BAL", "sum")
    )
    new = t[t["BF_OVRD_TMCNT"].eq(0) & (t["AF_OVRD_TMCNT"] >= 1)].groupby(["AF_BASE_YM", "자회사구분"], as_index=False).agg(
        신규연체발생금액=("BF_LOAN_PCPL_BAL", "sum")
    )

    m = base.merge(new, on=["AF_BASE_YM", "자회사구분"], how="left")
    m["신규연체발생금액"] = m["신규연체발생금액"].fillna(0.0)
    m["신규연체발생률"] = np.where(m["BF0잔액"] > 0, m["신규연체발생금액"] / m["BF0잔액"], np.nan)
    m = m.rename(columns={"AF_BASE_YM": "기준년월"})

    out = s.merge(m[["기준년월", "자회사구분", "신규연체발생금액", "신규연체발생률"]],
                  on=["기준년월", "자회사구분"], how="left")

    out["기준년월"] = pd.Categorical(out["기준년월"], categories=yms, ordered=True)
    return out.sort_values(["기준년월", "자회사구분"])

def make_soundness_chart(sound_df: pd.DataFrame, trans_df: pd.DataFrame, product: str, yms: list[str], companies: list[str]):
    g = _agg_soundness_monthly(sound_df, trans_df, product, yms).copy()
    g["YM"] = g["기준년월"].astype(str).map(_to_ym_str)
    g["YM_LABEL"] = g["YM"].str.slice(2, 4) + "." + g["YM"].str.slice(4, 6)

    yms_norm = [ _to_ym_str(x) for x in yms ]
    yms_label = [s[2:4] + "." + s[4:6] for s in yms_norm]

    g = g.groupby(["YM", "YM_LABEL", "자회사구분"], as_index=False).agg(
        신규연체금액=("신규연체발생금액", "sum"),
        신규연체율=("신규연체발생률", "mean"),
        실질연체율=("실질연체율(30+)", "mean"),
    )
    g["YM"] = pd.Categorical(g["YM"], categories=yms_norm, ordered=True)
    g = g.sort_values(["자회사구분", "YM"])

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

        fig.add_trace(
            go.Bar(
                x=d["YM_LABEL"], y=d["신규연체금액"]/1e8,
                name="신규연체금액(억)" if i == 1 else None,
                opacity=0.85, showlegend=(i == 1),
                marker_color=COMPANY_BAR_COLOR.get(co, "#888888"),
            ),
            row=i, col=1, secondary_y=False
        )
        fig.add_trace(
            go.Scatter(
                x=d["YM_LABEL"], y=d["신규연체율"]*100,
                mode="lines+markers",
                name="신규연체발생률(%)" if i == 1 else None,
                showlegend=(i == 1),
                line=dict(width=2, color=COMPANY_BAR_COLOR.get(co, "#888888")),
                marker=dict(symbol="circle", size=8, color="white", line=dict(color="black", width=1.5)),
            ),
            row=i, col=1, secondary_y=True
        )
        fig.add_trace(
            go.Scatter(
                x=d["YM_LABEL"], y=d["실질연체율"]*100,
                mode="lines+markers",
                name="실질연체율(30+)(%)" if i == 1 else None,
                showlegend=(i == 1),
                line=dict(dash="dot"),
                marker=dict(symbol="circle-open", color="black"),
            ),
            row=i, col=1, secondary_y=True
        )

        fig.update_yaxes(title_text="신규연체금액(억)" if i == 1 else "", tickformat=",.0f", row=i, col=1, secondary_y=False)
        fig.update_yaxes(title_text="비율(%)" if i == 1 else "", tickformat=".2f", row=i, col=1, secondary_y=True)

    fig.update_xaxes(type="category", categoryorder="array", categoryarray=yms_label)
    fig.update_layout(
        title=dict(text=product, x=0.0, xanchor="left", y=0.98, yanchor="top", font=dict(size=20)),
        legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02),
        margin=dict(l=40, r=140, t=80, b=40),
        height=900,
    )
    return fig

def add_last2_labels(fig, df, x_col, y_col, row, col, y_mult=100, fmt="{:.2f}"):
    last2 = df.dropna(subset=[y_col]).tail(2)
    if last2.empty:
        return
    fig.add_trace(
        go.Scatter(
            x=last2[x_col],
            y=last2[y_col] * y_mult,
            mode="text",
            text=[fmt.format(v * y_mult) for v in last2[y_col]],
            textposition=["top center", "bottom center"],
            showlegend=False,
        ),
        row=row,
        col=col,
    )

def make_vintage_chart(vintage_df: pd.DataFrame, product: str, yms: list[str], companies: list[str], max_mob: int = 19):
    v = vintage_df[vintage_df["상품구분"] == product].copy()
    if v.empty:
        return None, None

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

        cohorts = [c for c in yms if c in dv["취급월"].unique()]
        if not cohorts:
            cohorts = sorted(dv["취급월"].unique())
        latest = cohorts[-1]

        dv["v_rate"] = np.where(dv["취급액"] > 0, dv["경과개월말시점미해제연체금액(30d+)"] / dv["취급액"], np.nan)

        last_point = dv.sort_values("경과개월수").groupby("취급월").tail(1)[["취급월", "v_rate"]].dropna()
        if last_point.empty:
            best = latest
            worst = latest
        else:
            best = last_point.sort_values("v_rate").iloc[0]["취급월"]
            worst = last_point.sort_values("v_rate").iloc[-1]["취급월"]

        avg_curve = dv.groupby("경과개월수", as_index=False).agg(avg=("v_rate", "mean"))

        def cohort_curve(cohort):
            return dv[dv["취급월"] == cohort].groupby("경과개월수", as_index=False).agg(rate=("v_rate", "mean"))

        c_latest = cohort_curve(latest)
        c_best = cohort_curve(best)
        c_worst = cohort_curve(worst)

        # Avg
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
            avg_curve.rename(columns={"avg": "rate"}),
            x_col="경과개월수",
            y_col="rate",
            row=i,
            col=1,
            y_mult=100,
            fmt="{:.2f}"
        )

        # Best / Worst / Latest
        for name, curve in [("Best", c_best), ("Worst", c_worst), ("Latest", c_latest)]:
            fig.add_trace(
                go.Scatter(
                    x=curve["경과개월수"],
                    y=curve["rate"] * 100,
                    mode="lines+markers",
                    name=name if show_leg else None,
                    showlegend=show_leg,
                ),
                row=i, col=1
            )
            add_last2_labels(fig, curve, "경과개월수", "rate", i, 1, y_mult=100, fmt="{:.2f}")

        # Latest table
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

    fig.update_xaxes(title_text="MOB(경과개월수)")
    fig.update_yaxes(title_text="빈티지(%)", tickformat=".2f")
    fig.update_layout(
        title=dict(text=product, x=0.0, xanchor="left", y=0.98, yanchor="top", font=dict(size=20)),
        legend=dict(orientation="v", yanchor="top", y=1.0, xanchor="left", x=1.02),
        margin=dict(l=40, r=140, t=80, b=40),
        height=920,
    )

    table_df = pd.concat(latest_tables.values(), axis=0).fillna(0) if latest_tables else None
    return fig, table_df


# =========================================================
# Sidebar Navigation
# - Top 카테고리: 선택 불가(텍스트)
# - Sub 메뉴: 항상 노출, 선택 가능
# - 기본 선택 없음(placeholder) / 로그인 후 기본 화면은 대시보드
# =========================================================
require_login()
auth = get_auth()

st.sidebar.markdown("### 메뉴")
st.sidebar.caption(f"접속: **{auth.get('company')}** / ID: **{auth.get('id')}**")
if st.sidebar.button("로그아웃"):
    logout()

st.sidebar.divider()

# 선택값은 '— 선택 —' placeholder로 기본값(미선택) 유지
PLACEHOLDER = "— 선택 —"

def _init_selectbox(key: str):
    if key not in st.session_state:
        st.session_state[key] = PLACEHOLDER

def _set_route(new_route: str):
    st.session_state["route"] = new_route

# ===== 📊 모니터링 =====
st.sidebar.markdown("#### 📊 모니터링")
_init_selectbox("sb_mon")
mon_choice = st.sidebar.selectbox(
    "모니터링",
    [
        PLACEHOLDER,
        "그룹 소매여신 리스크 현황 대시보드",
        "시장/외부지표",
        "AI Prioritization (우선순위)",
        "지표 상세 분석 & 판단 근거",
    ],
    key="sb_mon",
    label_visibility="collapsed",
)
MON_ROUTE = {
    "그룹 소매여신 리스크 현황 대시보드": "MON_DASHBOARD",
    "시장/외부지표": "MON_MARKET",
    "AI Prioritization (우선순위)": "MON_PRIOR",
    "지표 상세 분석 & 판단 근거": "MON_DETAIL",
}
if mon_choice in MON_ROUTE:
    _set_route(MON_ROUTE[mon_choice])

st.sidebar.divider()

# ===== 📝 리포트 =====
st.sidebar.markdown("#### 📝 리포트")
_init_selectbox("sb_report")
rep_choice = st.sidebar.selectbox(
    "리포트",
    [PLACEHOLDER, "자동 리포트 생성"],
    key="sb_report",
    label_visibility="collapsed",
)
if rep_choice == "자동 리포트 생성":
    _set_route("REPORT")

st.sidebar.divider()

# ===== 🗂️ 데이터 관리 =====
st.sidebar.markdown("#### 🗂️ 데이터 관리")
_init_selectbox("sb_data")
data_choice = st.sidebar.selectbox(
    "데이터 관리",
    [
        PLACEHOLDER,
        "(자회사) 업로드 및 검증",
        "(지주) 데이터 업로드현황",
    ],
    key="sb_data",
    label_visibility="collapsed",
)
DATA_ROUTE = {
    "(자회사) 업로드 및 검증": "DATA_SUBSIDIARY",
    "(지주) 데이터 업로드현황": "DATA_HOLDING",
}
if data_choice in DATA_ROUTE:
    _set_route(DATA_ROUTE[data_choice])

# ✅ 로그인 후 첫 화면: 대시보드
route = st.session_state.get("route", "MON_DASHBOARD")
# Page: Data Management
# - (자회사) 업로드 및 검증: 4개 카테고리 업로드 감지 → 버튼 1개로 일괄 검증
# - (지주) 데이터 업로드현황: 제출률/오류/경고/미제출 집계 + 리스트
# =========================================================
if route in ("DATA_HOLDING", "DATA_SUBSIDIARY"):
    is_holding_view = (route == "DATA_HOLDING")

    # RBAC: 자회사 사용자가 '지주' 화면을 선택한 경우 자동으로 '자회사'로 전환
    if is_holding_view and auth.get("role") != "GROUP_ADMIN":
        st.info("자회사 계정은 '(지주) 데이터 업로드현황'에 접근할 수 없습니다. '(자회사) 업로드 및 검증'으로 전환합니다.")
        st.session_state["sb_data"] = "(자회사) 업로드 및 검증"
        st.session_state["route"] = "DATA_SUBSIDIARY"
        st.rerun()

    st.caption("※ 본 화면의 데이터는 가상 데이터를 기반으로 구성되었습니다.")
    st.caption(
        f"정의 고정: 하위등급(NICE6↓)=CB≥{LOW_GRADE_MIN_CB} / 3M빈티지=MOB={VINTAGE_3M_MOB} 시점 30+ 미해제 연체금액 ÷ 취급액"
    )

    # =========================================================
    # (지주) 데이터 업로드현황 — 단일 컬럼 구성
    # =========================================================
    if is_holding_view:
        st.title("데이터 관리 — (지주) 데이터 업로드현황")

        st.subheader("제출 컨텍스트")

        # 기준년월: dropdown(요구사항)
        sel_ym = st.selectbox("기준년월(YYYYMM)", yms, index=len(yms) - 1, key="dm_hold_ym")

        # 상품: 한 줄 radio(요구사항)
        _prd_map = {
            "비대면신용대출": "내국인 비대면 신용대출",
            "자동차담보대출": "자동차담보대출",
            "외국인대출": "외국인 대출",
        }
        sel_prd_label = st.radio(
            "상품",
            list(_prd_map.keys()),
            horizontal=True,
            key="dm_hold_prd",
        )
        sel_prd = _prd_map[sel_prd_label]

        st.divider()
        st.subheader("업로드 현황 요약")

        # 집계 범위: 지주 계정 scope 내 자회사들
        scope_cos = auth["scope"] if auth.get("role") == "GROUP_ADMIN" else [auth.get("company")]

        # 현재 컨텍스트(상품/월) 기준: 자회사별 4개 카테고리 제출 상태
        rows = []
        for co in scope_cos:
            key = f"submit_status::{co}::{sel_prd}::{sel_ym}"
            stt = st.session_state.get(
                key,
                {"취급": "미제출", "건전성": "미제출", "전이율": "미제출", "빈티지": "미제출"},
            )
            rows.append(
                {
                    "자회사": co,
                    "취급": stt.get("취급", "미제출"),
                    "건전성": stt.get("건전성", "미제출"),
                    "전이율": stt.get("전이율", "미제출"),
                    "빈티지": stt.get("빈티지", "미제출"),
                }
            )

        df_stat = pd.DataFrame(rows)

        # 전체 집계(4개 카테고리 셀 기준)
        flat = df_stat[["취급", "건전성", "전이율", "빈티지"]].values.flatten().tolist()
        total_cells = len(flat)
        cnt_done = sum(1 for x in flat if x == "제출완료")
        cnt_warn = sum(1 for x in flat if x == "경고")
        cnt_err = sum(1 for x in flat if x == "검증오류")
        cnt_none = sum(1 for x in flat if x == "미제출")
        rate_done = (cnt_done / total_cells) if total_cells else 0.0

        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("제출률", f"{rate_done*100:.1f}%")
        m2.metric("제출완료", f"{cnt_done}")
        m3.metric("경고", f"{cnt_warn}")
        m4.metric("검증오류", f"{cnt_err}")
        m5.metric("미제출", f"{cnt_none}")

        st.subheader("자회사별 제출 현황(상세)")

        def _badge(x: str) -> str:
            return {
                "제출완료": "✅ 제출완료",
                "경고": "⚠️ 경고",
                "검증오류": "❌ 검증오류",
                "미제출": "⏳ 미제출",
            }.get(x, str(x))

        show = df_stat.copy()
        for c in ["취급", "건전성", "전이율", "빈티지"]:
            show[c] = show[c].apply(_badge)

        st.dataframe(show, use_container_width=True, hide_index=True)
        st.caption("※ 집계는 현재 선택한 '상품/기준년월' 컨텍스트 기준입니다.")

    # =========================================================
    # (자회사) 업로드 및 검증: 기존 화면 유지(일괄 검증 포함)
    # =========================================================
    else:
        left, right = st.columns([1.15, 1.85])

        with left:
            st.title("데이터 관리 — (자회사) 업로드 및 검증")
            st.subheader("제출 컨텍스트")

            # 권한: 지주(그룹)는 대상 선택 가능, 자회사는 본인 고정
            if auth["role"] == "GROUP_ADMIN":
                target_co = st.selectbox("대상 자회사", auth["scope"], key="dm_target_co")
            else:
                target_co = auth["company"]
                st.text_input("대상 자회사", value=target_co, disabled=True, key="dm_target_co_fixed")

            sel_prd = st.selectbox("상품", products, key="dm_prd")
            sel_ym = st.selectbox("기준년월(YYYYMM)", yms, index=len(yms) - 1, key="dm_ym")

            # 제출 체크리스트 상태 저장키
            submit_key = f"submit_status::{target_co}::{sel_prd}::{sel_ym}"
            if submit_key not in st.session_state:
                st.session_state[submit_key] = {"취급": "미제출", "건전성": "미제출", "전이율": "미제출", "빈티지": "미제출"}
            status = st.session_state[submit_key]

            st.markdown("### 제출 체크리스트")
            for k in ["취급", "건전성", "전이율", "빈티지"]:
                badge = {"미제출": "⏳", "검증오류": "❌", "경고": "⚠️", "제출완료": "✅"}.get(status[k], "⏳")
                st.write(f"- **{k}** : {badge} {status[k]}")

            st.divider()
            st.subheader("표준 템플릿 다운로드")
            st.download_button("취급 템플릿(CSV)", data=TEMPLATE_ORIGINATION, file_name="template_origination.csv", mime="text/csv")
            st.download_button("건전성 템플릿(CSV)", data=TEMPLATE_SOUNDNESS, file_name="template_soundness.csv", mime="text/csv")
            st.download_button("전이율 템플릿(CSV)", data=TEMPLATE_TRANSITION, file_name="template_transition.csv", mime="text/csv")
            st.download_button("빈티지 템플릿(CSV)", data=TEMPLATE_VINTAGE, file_name="template_vintage.csv", mime="text/csv")

            st.info("데모: 업로드 없이도 모니터링 메뉴에서 랜덤 데이터 기반 화면이 동작합니다.")

        with right:
            st.subheader("파일 업로드 & 제출 데이터 검증(일괄)")

            # 컨텍스트별 업로드 저장공간
            upload_store_key = f"uploads::{target_co}::{sel_prd}::{sel_ym}"
            if upload_store_key not in st.session_state:
                st.session_state[upload_store_key] = {}  # kind -> {"df":..., "errors":..., "warnings":...}

            # 4개 업로더(업로드 여부 감지)
            up_cols = st.columns(2)
            with up_cols[0]:
                up_o = st.file_uploader("취급 CSV 업로드", type=["csv"], key=f"up_o::{target_co}::{sel_prd}::{sel_ym}")
                up_s = st.file_uploader("건전성 CSV 업로드", type=["csv"], key=f"up_s::{target_co}::{sel_prd}::{sel_ym}")
            with up_cols[1]:
                up_t = st.file_uploader("전이율 CSV 업로드", type=["csv"], key=f"up_t::{target_co}::{sel_prd}::{sel_ym}")
                up_v = st.file_uploader("빈티지 CSV 업로드", type=["csv"], key=f"up_v::{target_co}::{sel_prd}::{sel_ym}")

            uploads = {
                "취급": up_o,
                "건전성": up_s,
                "전이율": up_t,
                "빈티지": up_v,
            }

            uploaded_kinds = [k for k, f in uploads.items() if f is not None]
            st.caption(f"업로드 감지: **{len(uploaded_kinds)} / 4** ( {', '.join(uploaded_kinds) if uploaded_kinds else '—'} )")

            # 버튼 하나로 일괄 검증
            if st.button("제출 데이터 검증", type="primary"):
                any_validated = False
                for kind, file in uploads.items():
                    if file is None:
                        # 업로드 안 된 항목은 미제출 유지
                        continue
                    try:
                        df = pd.read_csv(file)

                        # 권한 체크(자회사 사용자가 다른 자회사 데이터를 올리는 상황 방지)
                        if auth["role"] != "GROUP_ADMIN":
                            if kind in ["취급", "건전성"] and "자회사구분" in df.columns:
                                if (df["자회사구분"].astype(str) != auth["company"]).any():
                                    st.session_state[upload_store_key][kind] = {
                                        "df": df,
                                        "errors": ["권한 오류: 본인 회사 데이터만 업로드할 수 있습니다."],
                                        "warnings": [],
                                    }
                                    status[kind] = "검증오류"
                                    continue
                            if kind == "빈티지" and "자회사" in df.columns:
                                if (df["자회사"].astype(str) != auth["company"]).any():
                                    st.session_state[upload_store_key][kind] = {
                                        "df": df,
                                        "errors": ["권한 오류: 본인 회사 데이터만 업로드할 수 있습니다."],
                                        "warnings": [],
                                    }
                                    status[kind] = "검증오류"
                                    continue

                        errors, warnings = validate_df(df, kind)

                        st.session_state[upload_store_key][kind] = {
                            "df": df,
                            "errors": errors,
                            "warnings": warnings,
                        }

                        # 체크리스트 상태 갱신
                        if errors:
                            status[kind] = "검증오류"
                        else:
                            status[kind] = "경고" if warnings else "제출완료"

                        any_validated = True

                    except Exception as e:
                        st.session_state[upload_store_key][kind] = {
                            "df": None,
                            "errors": [f"파일 읽기/검증 실패: {e}"],
                            "warnings": [],
                        }
                        status[kind] = "검증오류"
                        any_validated = True

                st.session_state[submit_key] = status
                if any_validated:
                    st.toast("제출 데이터 검증 완료(데모).", icon="✅")

            st.divider()
            st.subheader("검증 결과(제출한 항목 전체)")

            # 결과 요약 테이블
            store = st.session_state.get(upload_store_key, {})
            summary_rows = []
            for kind in ["취급", "건전성", "전이율", "빈티지"]:
                rec = store.get(kind)
                if rec is None:
                    summary_rows.append({"구분": kind, "업로드": "미제출", "오류": "-", "경고": "-"})
                else:
                    errs = rec.get("errors", [])
                    warns = rec.get("warnings", [])
                    summary_rows.append({
                        "구분": kind,
                        "업로드": "제출",
                        "오류": len(errs),
                        "경고": len(warns),
                    })

            st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

            # 상세 결과
            for kind in ["취급", "건전성", "전이율", "빈티지"]:
                rec = store.get(kind)
                if rec is None:
                    continue
                with st.expander(f"{kind} 상세 결과", expanded=False):
                    df = rec.get("df")
                    if isinstance(df, pd.DataFrame) and not df.empty:
                        st.write("업로드 미리보기", df.head(20))
                    errs = rec.get("errors", [])
                    warns = rec.get("warnings", [])
                    if errs:
                        st.error("오류 목록")
                        for e in errs:
                            st.write("•", e)
                    if warns:
                        st.warning("경고 목록(참고)")
                        for w in warns:
                            st.write("•", w)

            st.divider()
            st.subheader("제출 확정(데모)")
            st.caption("검증 결과가 '검증오류'가 없는 항목은 제출 확정이 가능하다는 가정입니다.")
            st.text_area("제출 코멘트(특이사항/정정 사유)", height=80, key=f"dm_comment::{target_co}::{sel_prd}::{sel_ym}")

            if st.button("제출 확정(데모)", type="primary", key=f"dm_submit::{target_co}::{sel_prd}::{sel_ym}"):
                st.toast("제출 확정 완료(데모).", icon="✅")
# =========================================================
# Page: Monitoring - Dashboard (Existing Screen2 moved)
# =========================================================
elif route == "MON_DASHBOARD":
    st.title("모니터링 — 그룹 소매여신 리스크 현황 대시보드")
    st.caption("※ 본 화면의 데이터는 가상 데이터를 기반으로 구성되었습니다.")
    st.caption(f"정의 고정: 하위등급비중=CB≥{LOW_GRADE_MIN_CB} / 3M빈티지=MOB={VINTAGE_3M_MOB} / 신규연체=정상(0)→연체(1~4) 진입")

    f1, f2, f3, f4 = st.columns([1, 1, 1, 1.2])
    with f1:
        sel_prd = st.selectbox("상품", products, index=0, key="m_prd")
    with f2:
        sel_ym = st.selectbox("기준년월(YYYYMM)", yms, index=len(yms) - 1, key="m_ym")

    with f3:
        if auth["role"] == "GROUP_ADMIN":
            sel_co = st.selectbox("자회사", ["그룹(전체)"] + companies, index=0, key="m_co")
        else:
            # 자회사 사용자는 본인 회사 + 그룹(전체)만
            sel_co = st.selectbox("자회사", ["그룹(전체)", auth["company"]], index=0, key="m_co")

    with f4:
        view_months = st.slider("검토기간", min_value=6, max_value=18, value=12, step=1)

    yms_view = yms[-view_months:]

    ts2 = build_panel_timeseries(None if sel_co == "그룹(전체)" else sel_co, sel_prd)
    ctx = f"{sel_co}::{sel_prd}"
    render_mom_block(ts2, context_key=ctx)

    st.divider()
    st.subheader("① 취급 (취급액 / 금리 / CB등급)")
    fig1 = make_origination_chart(orig, sel_prd, yms_view, companies)
    st.plotly_chart(fig1, use_container_width=True)

    st.divider()
    st.subheader("② 건전성 (신규연체금액 / 신규연체발생률 / 실질연체율(30+))")
    fig2 = make_soundness_chart(sound, trans, sel_prd, yms_view, companies)
    st.plotly_chart(fig2, use_container_width=True)

    st.divider()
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


# =========================================================
# Page: Monitoring - Market / External Indicators (New)
# =========================================================

elif route == "MON_MARKET":
    st.title("모니터링 — 시장/외부지표")
    st.caption("※ 본 화면의 데이터는 데모용 가상 데이터입니다(업권별 취급/금리/연체/신용구제).")

    # ---------------------------------------------------------
    # Context (상품/기간)
    # ---------------------------------------------------------
    top1, top2 = st.columns([2, 1])
    with top1:
        sel_prd = st.radio(
            "상품",
            ["내국인 비대면 신용대출", "자동차담보대출", "외국인 대출"],
            horizontal=True,
            key="mkt_prd",
        )
    with top2:
        months = st.slider("표시기간", 6, 18, 12, 1, key="mkt_months")

    yms_view = yms[-months:]
    yms_norm = [str(x).replace(".0", "").replace("-", "").replace("/", "").strip() for x in yms_view]
    yms_label = [s[2:4] + "." + s[4:6] for s in yms_norm]

    def _prep_market(df: pd.DataFrame):
        out = df.copy()
        out["YM"] = out["기준년월"].map(_to_ym_str)
        out = out[out["YM"].isin(yms_norm)].copy()
        out["YM"] = pd.Categorical(out["YM"], categories=yms_norm, ordered=True)
        out = out.sort_values(["YM", "업권"])
        out["YM_LABEL"] = out["YM"].astype(str).str.slice(2, 4) + "." + out["YM"].astype(str).str.slice(4, 6)
        return out

    def _company_orig_series(company_name: str):
        g = _agg_origination_monthly(orig, sel_prd, yms_view)
        d = g[g["자회사구분"] == company_name].copy()
        if d.empty:
            return None
        d["YM"] = d["기준년월"].map(_to_ym_str)
        d = d[d["YM"].isin(yms_norm)].copy()
        d = d.groupby("YM", as_index=False).agg(val=("취급액", "sum"))
        d["YM"] = pd.Categorical(d["YM"], categories=yms_norm, ordered=True)
        d = d.sort_values("YM")
        d["YM_LABEL"] = d["YM"].astype(str).str.slice(2, 4) + "." + d["YM"].astype(str).str.slice(4, 6)
        d["val"] = d["val"] / 1e8  # 억
        return d[["YM_LABEL", "val"]]

    def _company_dq_series(company_name: str):
        g = _agg_soundness_monthly(sound, trans, sel_prd, yms_view)
        d = g[g["자회사구분"] == company_name].copy()
        if d.empty:
            return None
        d["YM"] = d["기준년월"].map(_to_ym_str)
        d = d[d["YM"].isin(yms_norm)].copy()
        d["YM"] = pd.Categorical(d["YM"], categories=yms_norm, ordered=True)
        d = d.sort_values("YM")
        d["YM_LABEL"] = d["YM"].astype(str).str.slice(2, 4) + "." + d["YM"].astype(str).str.slice(4, 6)
        d["val"] = (d["실질연체율(30+)"] * 100).astype(float)
        return d[["YM_LABEL", "val"]]

    def _company_rate_series(company_name: str):
        ts = build_panel_timeseries(company_name, sel_prd)
        if ts is None or ts.empty:
            return None
        d = ts[ts["기준년월"].isin(yms_view)].copy()
        d["YM"] = d["기준년월"].map(_to_ym_str)
        d["YM"] = pd.Categorical(d["YM"], categories=yms_norm, ordered=True)
        d = d.sort_values("YM")
        d["YM_LABEL"] = d["YM"].astype(str).str.slice(2, 4) + "." + d["YM"].astype(str).str.slice(4, 6)
        d["val"] = d["취급가중금리(%)"].astype(float)
        return d[["YM_LABEL", "val"]]

    sectors = ["시중은행", "지방은행", "카드", "캐피탈", "인뱅", "저축은행"]
    sector_choice = st.selectbox("업권 선택(필터)", ["전체"] + sectors, key="mkt_sector")

    # =========================================================
    # 1) 업권별 현황 - 취급/연체
    # =========================================================
    st.subheader("1) 업권별 현황 — 취급/연체")

    dfm = _prep_market(market)
    df_view = dfm if sector_choice == "전체" else dfm[dfm["업권"] == sector_choice].copy()

    # (a) 취급
    fig_org = px.line(
        df_view,
        x="YM_LABEL",
        y="업권취급(억)",
        color="업권" if sector_choice == "전체" else None,
        markers=True,
        title="업권별 취급(억)",
    )
    fig_org.update_xaxes(type="category", categoryorder="array", categoryarray=yms_label)

    # 업권 선택 시: 해당 업권 + JB 계열(조건부) 오버레이
    overlay_companies = []
    if sector_choice == "지방은행":
        overlay_companies = ["전북은행", "광주은행"]
    elif sector_choice == "캐피탈":
        overlay_companies = ["JB우리캐피탈"]

    for co_name in overlay_companies:
        series = _company_orig_series(co_name)
        if series is not None and not series.empty:
            fig_org.add_trace(
                go.Scatter(
                    x=series["YM_LABEL"],
                    y=series["val"],
                    mode="lines+markers",
                    name=co_name,
                )
            )

    st.plotly_chart(fig_org, use_container_width=True)

    # (b) 연체(실질연체율 30+)
    fig_dq = px.line(
        df_view,
        x="YM_LABEL",
        y="업권연체율(%)",
        color="업권" if sector_choice == "전체" else None,
        markers=True,
        title="업권별 연체율(%)",
    )
    fig_dq.update_xaxes(type="category", categoryorder="array", categoryarray=yms_label)

    for co_name in overlay_companies:
        series = _company_dq_series(co_name)
        if series is not None and not series.empty:
            fig_dq.add_trace(
                go.Scatter(
                    x=series["YM_LABEL"],
                    y=series["val"],
                    mode="lines+markers",
                    name=co_name,
                )
            )

    st.plotly_chart(fig_dq, use_container_width=True)

    st.divider()

    # =========================================================
    # 2) 시장 취급금리
    # =========================================================
    st.subheader("2) 시장 취급금리")

    fig_rate = px.line(
        df_view,
        x="YM_LABEL",
        y="업권평균금리(%)",
        color="업권" if sector_choice == "전체" else None,
        markers=True,
        title="업권별 취급금리(%)",
    )
    fig_rate.update_xaxes(type="category", categoryorder="array", categoryarray=yms_label)

    # (옵션) 업권 선택 시 JB 계열 금리도 같이 비교
    for co_name in overlay_companies:
        series = _company_rate_series(co_name)
        if series is not None and not series.empty:
            fig_rate.add_trace(
                go.Scatter(
                    x=series["YM_LABEL"],
                    y=series["val"],
                    mode="lines+markers",
                    name=f"{co_name}(내부)",
                )
            )

    st.plotly_chart(fig_rate, use_container_width=True)

    st.divider()

    # =========================================================
    # 3) 신용구제현황
    # =========================================================
    st.subheader("3) 신용구제현황")

    cr = _prep_market(credit_relief.rename(columns={"신용구제금액(억)": "val_amt", "신용구제건수": "val_cnt"}))
    cr_view = cr if sector_choice == "전체" else cr[cr["업권"] == sector_choice].copy()

    fig_rel_amt = px.line(
        cr_view,
        x="YM_LABEL",
        y="val_amt",
        color="업권" if sector_choice == "전체" else None,
        markers=True,
        title="업권별 신용구제금액(억)",
    )
    fig_rel_amt.update_xaxes(type="category", categoryorder="array", categoryarray=yms_label)
    st.plotly_chart(fig_rel_amt, use_container_width=True)

    fig_rel_cnt = px.bar(
        cr_view,
        x="YM_LABEL",
        y="val_cnt",
        color="업권" if sector_choice == "전체" else None,
        barmode="group",
        title="업권별 신용구제건수",
    )
    fig_rel_cnt.update_xaxes(type="category", categoryorder="array", categoryarray=yms_label)
    st.plotly_chart(fig_rel_cnt, use_container_width=True)

    with st.expander("원천 테이블(데모)"):
        show1 = df_view[["YM_LABEL", "업권", "업권평균금리(%)", "업권연체율(%)", "업권취급(억)"]].copy()
        show2 = cr_view[["YM_LABEL", "업권", "val_amt", "val_cnt"]].copy()
        show2 = show2.rename(columns={"val_amt": "신용구제금액(억)", "val_cnt": "신용구제건수"})
        st.dataframe(show1, use_container_width=True, hide_index=True)
        st.dataframe(show2, use_container_width=True, hide_index=True)



elif route == "MON_PRIOR":
    st.title("모니터링 — AI Prioritization: 점검 우선순위")
    st.caption("※ 본 화면의 데이터는 가상 데이터를 기반으로 구성되었습니다.")
    st.caption(
        "구성: (1) Explainable Rule  (2) 이상탐지(다변량 패턴)  (3) 업권 대비 초과악화  (4) 규모(Impact)"
    )

    # 평가 기준년월 선택(기본: 최신)
    eval_ym = st.selectbox("평가 기준년월", yms, index=len(yms) - 1, key="prior_eval_ym")

    # 전체 스캔
    recs = []
    for co in companies:
        for prd in products:
            ts2 = build_panel_timeseries(co, prd)
            pr_all = prioritization_rules(ts2)

            # 선택한 평가월의 행
            pr_all["YM"] = pr_all["기준년월"].astype(str)
            if eval_ym not in pr_all["YM"].values:
                continue
            pr2 = pr_all[pr_all["YM"] == eval_ym].iloc[0]

            trigger = []
            if pr2.get("룰1_하위등급상승", False):
                trigger.append("하위등급")
            if pr2.get("룰2_3M빈티지상승", False):
                trigger.append("3M빈티지")
            if pr2.get("룰3_금리상승50bp", False):
                trigger.append("금리")

            # Rule score(0~1)
            rule_score = float(pr2.get("RiskScore(0-3)", 0.0)) / 3.0

            # Anomaly score(0~1)
            anom_score, anom_dbg = _z_anomaly_score(ts2, eval_ym, window=12)

            # External gap score(0~1)
            sector = COMPANY_TO_SECTOR.get(co, None)
            ext_score = 0.0
            ext_dbg = {}
            if sector:
                ext_score, ext_dbg = _external_gap_score(ts2, eval_ym, market, sector)

            # Impact raw (나중에 min-max)
            impact_raw = 0.6 * float(pr2.get("취급액", 0.0)) + 0.4 * float(pr2.get("실질연체금액(30+)", 0.0))

            recs.append({
                "자회사": co,
                "상품": prd,
                "위험단계": pr2.get("위험단계", "정상"),
                "Trigger": " / ".join(trigger) if trigger else "—",
                "RuleScore": rule_score,
                "AnomalyScore": float(anom_score),
                "ExternalGapScore": float(ext_score),
                "ImpactRaw": float(impact_raw),
                "하위등급비중_MoM_pp": float(pr2.get("하위등급비중_MoM_pp", np.nan)),
                "3M빈티지_MoM_pp": float(pr2.get("3M빈티지_MoM_pp", np.nan)),
                "금리_vs6m_bp": float(pr2.get("금리_vs6m_bp", np.nan)) if np.isfinite(pr2.get("금리_vs6m_bp", np.nan)) else np.nan,
                "ext_gap_rate_pp": float(ext_dbg.get("gap_rate_pp", np.nan)) if ext_dbg else np.nan,
                "ext_gap_dq_pp": float(ext_dbg.get("gap_dq_pp", np.nan)) if ext_dbg else np.nan,
            })

    rank = pd.DataFrame(recs)
    if rank.empty:
        st.warning("평가 가능한 데이터가 없습니다.")
    else:
        # Impact min-max → 0~1
        rank["ImpactScore"] = _minmax_norm(rank["ImpactRaw"])

        # 최종 PriorityScore(0~100)
        rank["PriorityScore"] = rank.apply(
            lambda r: score_priority_components(
                r["RuleScore"], r["AnomalyScore"], r["ExternalGapScore"], r["ImpactScore"]
            ),
            axis=1
        ).round(1)

        # 이상탐지 상대순위(퍼센타일 느낌)
        rank["AnomRank"] = rank["AnomalyScore"].rank(pct=True)

        rank = rank.sort_values("PriorityScore", ascending=False).reset_index(drop=True)

        # 상단 요약
        st.subheader("🤖 AI 점검 추천 요약")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("점검 후보", f"{len(rank)} 건")
        c2.metric("Top1 자회사/상품", f"{rank.iloc[0]['자회사']} / {rank.iloc[0]['상품']}")
        c3.metric("Top1 점수", f"{rank.iloc[0]['PriorityScore']:.1f} / 100")
        c4.metric("Top1 이상탐지(상대)", f"상위 {100*(1-rank.iloc[0]['AnomRank']):.0f}%")

        # 우선순위 테이블
        st.subheader("🔥 그룹 Top 우선순위 (Explainable + Data-driven)")
        show_cols = [
            "자회사", "상품", "위험단계", "PriorityScore",
            "RuleScore", "AnomalyScore", "ExternalGapScore", "ImpactScore",
            "Trigger",
            "하위등급비중_MoM_pp", "3M빈티지_MoM_pp", "금리_vs6m_bp",
            "ext_gap_rate_pp", "ext_gap_dq_pp"
        ]
        show_cols = [c for c in show_cols if c in rank.columns]

        st.dataframe(
            rank[show_cols].style
                .applymap(style_stage, subset=["위험단계"])
                .format({
                    "PriorityScore": "{:.1f}",
                    "RuleScore": "{:.2f}",
                    "AnomalyScore": "{:.2f}",
                    "ExternalGapScore": "{:.2f}",
                    "ImpactScore": "{:.2f}",
                    "하위등급비중_MoM_pp": "{:+.2f}",
                    "3M빈티지_MoM_pp": "{:+.2f}",
                    "금리_vs6m_bp": "{:+.0f}",
                    "ext_gap_rate_pp": "{:+.2f}",
                    "ext_gap_dq_pp": "{:+.2f}",
                }),
            use_container_width=True,
            hide_index=True
        )
        st.caption("※ 본 우선순위는 ‘예측’이 아니라, 다요소 신호를 종합한 ‘점검 우선순위 추천(판단 보조)’입니다.")

        # 상세 선택 + 분해/설명
        st.markdown("### ✅ 상세 확인 대상(점수 분해/설명)")
        options = rank.apply(
            lambda r: f"{r['자회사']} | {r['상품']} | {r['위험단계']} | {r['PriorityScore']:.1f}",
            axis=1
        ).tolist()
        pick = st.selectbox("대상을 선택하세요", options, index=0, key="prior_pick")
        idx = options.index(pick)
        row = rank.iloc[idx].to_dict()

        # Screen4 기본값 전달(세션)
        st.session_state["p4_co"] = row["자회사"]
        st.session_state["p4_prd"] = row["상품"]

        # (1) 점수 분해 차트
        comp = pd.DataFrame({
            "component": ["Rule", "Anomaly", "External", "Impact"],
            "score": [
                row.get("RuleScore", 0.0) * 100,
                row.get("AnomalyScore", 0.0) * 100,
                row.get("ExternalGapScore", 0.0) * 100,
                row.get("ImpactScore", 0.0) * 100,
            ],
        })
        fig = px.bar(comp, x="component", y="score", text="score", title="PriorityScore 구성요소(0~100)")
        fig.update_traces(texttemplate="%{text:.0f}", textposition="outside")
        st.plotly_chart(fig, use_container_width=True)

        # (2) 설명 텍스트(데모)
        st.markdown("#### AI 설명(요약)")
        st.info(make_prior_explain_text(row))

        # (3) 수치 근거(간단)
        st.markdown("#### 근거(숫자)")
        st.write(f"- Rule 트리거: **{row.get('Trigger', '—')}**")
        st.write(f"- 이상탐지: **{row.get('AnomalyScore', 0.0):.2f}** (상위 {100*(1-row.get('AnomRank', 0.0)):.0f}% 수준)")
        st.write(f"- 업권 대비 금리 MoM 초과: **{row.get('ext_gap_rate_pp', np.nan):+.2f} %p**")
        st.write(f"- 업권 대비 연체 MoM 초과: **{row.get('ext_gap_dq_pp', np.nan):+.2f} %p**")

        st.info("👉 상세 드릴다운은 **모니터링 → 지표 상세 분석 & 판단 근거**에서 확인합니다.")


elif route == "MON_DETAIL":
    st.title("모니터링 — 지표 상세 분석 & 판단 근거")
    st.caption("AI가 추천한 우선 점검 대상(자회사×상품)에 대해 지표 추세/분해 분석/유사국면 참고를 제공합니다.")

    left, right = st.columns([1.1, 1.9])

    with left:
        default_co = st.session_state.get("p4_co", companies[0])
        default_prd = st.session_state.get("p4_prd", products[0])

        co_idx = companies.index(default_co) if default_co in companies else 0
        prd_idx = products.index(default_prd) if default_prd in products else 0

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

        st.markdown("#### 룰 발동(Explainable Rule)")
        st.write("- 룰1(하위등급비중 상승추세):", "🟡" if cur.get("룰1_하위등급상승", False) else "🟢")
        st.write("- 룰2(3M빈티지 상승추세):", "🟡" if cur.get("룰2_3M빈티지상승", False) else "🟢")
        st.write("- 룰3(금리 50bp↑):", "🟡" if cur.get("룰3_금리상승50bp", False) else "🟢")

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
        dfm["YM"] = dfm["기준년월"].astype(str).map(_to_ym_str)
        dfm["YM_LABEL"] = dfm["YM"].str.slice(2, 4) + "." + dfm["YM"].str.slice(4, 6)

        yms_norm = [ _to_ym_str(x) for x in yms ]
        yms_label = [s[2:4] + "." + s[4:6] for s in yms_norm]

        plot_col = col
        if is_ratio:
            dfm[plot_col] = dfm[plot_col] * 100

        title = f"{sel_metric} 추세(%)" if is_ratio else f"{sel_metric} 추세"
        fig = px.line(dfm, x="YM_LABEL", y=plot_col, markers=True, title=title)

        if is_ratio:
            fig.update_traces(mode="lines+markers+text",
                              text=[f"{v:.2f}%" for v in dfm[plot_col]],
                              textposition="top center")
        else:
            fig.update_traces(mode="lines+markers+text",
                              text=[f"{v:.2f}" for v in dfm[plot_col]],
                              textposition="top center")

        fig.update_xaxes(type="category", categoryorder="array", categoryarray=yms_label)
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
                by_cb, x="CB등급", y="금액비중(%)", color="구분", text="금액비중(%)",
                title=f"CB등급별 취급금액 비중(%) — {sel_ym} / {sel_channel}"
            )
            fig_cb.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
            fig_cb.update_layout(yaxis_title="금액비중(%)")
            st.plotly_chart(fig_cb, use_container_width=True)

            low_share = safe_div(by_cb.loc[by_cb["CB등급"] >= LOW_GRADE_MIN_CB, "취급금액"].sum(), total)
            st.info(f"하위등급비중(정의 고정: CB≥{LOW_GRADE_MIN_CB}) = {low_share*100:.2f}%")

        st.subheader("3) 판단 근거 텍스트(LLM 생성 예시)")

        # (1) 컨텍스트 계산
        ctx = get_llm_context_for_detail(sel_co, sel_prd, sel_ym)
        prompt = build_explain_prompt(ctx)

        # (2) UI
        use_llm = st.toggle("LLM 기반 문장 생성 사용(데모)", value=True)

        if "detail_llm_text" not in st.session_state:
            st.session_state["detail_llm_text"] = ""

        col_a, col_b = st.columns([1, 1])
        with col_a:
            if st.button("AI 판단근거 생성"):
                if use_llm:
                    st.session_state["detail_llm_text"] = call_llm(prompt)
                else:
                    st.session_state["detail_llm_text"] = fallback_llm_response(prompt)

        with col_b:
            if st.button("초기화"):
                st.session_state["detail_llm_text"] = ""

        # (3) 출력
        st.text_area(
            "생성된 판단근거(편집 가능)",
            value=st.session_state["detail_llm_text"],
            height=200
        )

        st.caption("※ 생성 문구는 'LLM 기반 분석 모듈을 통해 생성된 예시'이며, 의사결정을 자동화하지 않습니다.")


        st.subheader("4) 유사국면 참고(옵션, 데모)")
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
            sim_df = pd.DataFrame({"기준년월": feat["기준년월"], "유사도": sims}).sort_values("유사도", ascending=False).head(5)
            sim_df["유사도"] = sim_df["유사도"].round(3)
            st.dataframe(sim_df, use_container_width=True, hide_index=True)
        else:
            st.caption("유사도 계산을 위한 월 데이터가 부족합니다(데모).")

elif route == "REPORT":
    st.title("Report — 월간 자동 리포트(LLM 생성 예시)")
    st.caption("※ 리포트 본문 요약은 LLM 기반 텍스트 생성 모듈을 통해 생성된 예시입니다.")

    r1, r2, r3 = st.columns([1, 1, 2])
    with r1:
        scope = st.selectbox("리포트 범위", ["그룹", "자회사"])
    with r2:
        ym = st.selectbox("기준년월(YYYYMM)", yms, index=len(yms)-1)
    with r3:
        co = None
        if scope == "자회사":
            co = st.selectbox("자회사 선택", companies)

    if st.button("리포트 생성"):
        md = build_report_markdown(scope, ym, co=co)
        st.session_state["report_md"] = md

    md = st.session_state.get("report_md", "")
    if md:
        st.markdown(md)

        st.download_button(
            "리포트 다운로드(Markdown)",
            data=md.encode("utf-8"),
            file_name=f"risk_report_{scope}_{co if co else 'GROUP'}_{ym}.md",
            mime="text/markdown"
        )
    else:
        st.info("리포트 생성 버튼을 눌러주세요.")
