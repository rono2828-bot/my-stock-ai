import streamlit as st
import requests
import pandas as pd
import numpy as np
import yfinance as yf
import lightgbm as lgb
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import warnings

warnings.filterwarnings("ignore")

st.set_page_config(
    page_title="메르·샌드타이거 퀀트 AI",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    h1 { font-size: 1.45rem !important; }
    .stButton>button { width: 100%; height: 3rem; font-size: 1.05rem; font-weight: bold; border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Referer": "https://m.stock.naver.com/"
}

def parse_num(val):
    if val is None:
        return None
    s = str(val).replace(",", "").replace("%", "").replace("배", "").replace("원", "").replace("억", "").replace("주", "").strip()
    match = re.search(r"-?[\d.]+", s)
    return float(match.group()) if match else None

# ==============================================================================
# [핵심 엔진] 하프 켈리 공식(Half Kelly) 자금 관리 계산기
# ==============================================================================
def calc_kelly_allocation(total_capital, win_prob_pct, tp_pct, sl_pct, kelly_fraction=0.5, max_cap_ratio=0.25):
    p = win_prob_pct / 100.0
    q = 1.0 - p
    b = tp_pct / sl_pct
    kelly_f = p - (q / b)

    if kelly_f <= 0:
        return 0.0, 0

    safe_ratio = min(kelly_f * kelly_fraction, max_cap_ratio)
    invest_amount = int(total_capital * safe_ratio)
    return round(safe_ratio * 100, 1), invest_amount

@st.cache_data(ttl=1800)
def load_macro_data():
    tickers = ["^KS11", "^KQ11", "^VIX", "KRW=X"]
    raw = yf.download(tickers, start="2021-01-01", progress=False)["Close"].ffill()
    df = pd.DataFrame(index=raw.index)
    df["KOSPI_Ret_5d"] = raw["^KS11"].pct_change(5)
    df["KOSPI_Above_MA20"] = (raw["^KS11"] > raw["^KS11"].rolling(20).mean()).astype(int)
    df["KOSPI_Above_MA60"] = (raw["^KS11"] > raw["^KS11"].rolling(60).mean()).astype(int)
    df["KOSDAQ_Ret_5d"] = raw["^KQ11"].pct_change(5)
    df["KOSDAQ_Above_MA20"] = (raw["^KQ11"] > raw["^KQ11"].rolling(20).mean()).astype(int)
    df["VIX_Level"] = raw["^VIX"]
    df["USDKRW_Ret_5d"] = raw["KRW=X"].pct_change(5)
    df["USDKRW_Price"] = raw["KRW=X"]
    return df.dropna()

st.title("📈 메르·샌드타이거 × 켈리 AI")
st.caption(f"기준일: {datetime.today().strftime('%Y-%m-%d')} | 가격결정력(OPM) × 가치배당 × AI × 켈리공식")

with st.expander("💰 내 투자원금 및 켈리 공식(손익비) 설정 열기", expanded=True):
    c_cap1, c_cap2, c_cap3 = st.columns(3)
    with c_cap1:
        total_cash = st.number_input("총 투자 원금 (원)", min_value=1000000, max_value=1000000000, value=10000000, step=1000000)
    with c_cap2:
        kelly_mode = st.selectbox("켈리 비중 강도", ["하프 켈리 (0.5배 · 권장)", "쿼터 켈리 (0.25배 · 보수적)", "풀 켈리 (1.0배 · 공격적)"], index=0)
    with c_cap3:
        crash_guard = st.checkbox("하락장 매수 자동 잠금 (VIX≥25 방어)", value=True)

    k_frac = 0.5 if "하프" in kelly_mode else (0.25 if "쿼터" in kelly_mode else 1.0)

tab1, tab2, tab3 = st.tabs(["💎 메르·샌드타이거 AI", "⚡ 단타 슈팅 × 켈리 AI", "🛡️ 승률법칙 백테스트"])

# ==============================================================================
# [탭 1] 메르(가격결정력·수급) × 샌드타이거(재무·배당) × 시황 × 켈리 AI
# ==============================================================================
with tab1:
    st.markdown("**영업이익률 우상향(메르의 가격결정력)** + **샌드타이거 재무·배당** + **시황 AI 반등확률**을 14점 만점으로 채점합니다.")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        base_min_div = st.slider("기본 최소 배당률 (%)", min_value=2.0, max_value=6.0, value=3.0, step=0.5)
    with col_s2:
        scan_scope = st.slider("스캔 종목 범위 (시총 상위)", min_value=100, max_value=600, value=300, step=100)

    if st.button("🔍 메르·샌드타이거 × 켈리 발굴 시작", type="primary", key="btn_sandtiger"):
        p_bar = st.progress(0)
        status = st.empty()

        status.text("1/3단계: 글로벌·국내 시황 분석 중...")
        macro_df = load_macro_data()
        latest_m = macro_df.iloc[-1]

        kospi_ok = latest_m["KOSPI_Above_MA60"] == 1
        vix_now = float(latest_m["VIX_Level"])
        usdkrw_now = float(latest_m["USDKRW_Price"])
        is_danger_market = (not kospi_ok) and (vix_now >= 25.0)

        if is_danger_market:
            regime = "🔴 약세·공포장"
            eff_min_div = max(base_min_div, 4.0)
            eff_max_pbr = 0.85
            tp_v, sl_v = 0.08, 0.04
        elif not kospi_ok or vix_now >= 20.0:
            regime = "🟡 혼조·조정장"
            eff_min_div = max(base_min_div, 3.5)
            eff_max_pbr = 1.0
            tp_v, sl_v = 0.10, 0.05
        else:
            regime = "🟢 강세·안정장"
            eff_min_div = base_min_div
            eff_max_pbr = 1.2
            tp_v, sl_v = 0.12, 0.05

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("시황 국면", regime)
        m2.metric("코스피 60일선", "상회(양호)" if kospi_ok else "하회(주의)")
        m3.metric("VIX 지수", f"{vix_now:.1f}")
        m4.metric("원/달러 환율", f"{usdkrw_now:,.1f}원")

        if crash_guard and is_danger_market:
            st.error("🚨 [하락장 방어막 발동] 공포장 구간이므로 켈리 공식 신규 매수 비중이 0%로 제한됩니다.")

        candidates_v = []
        pages_needed = max(1, (scan_scope // 2) // 100)
        step_cnt = 0
        total_steps = pages_needed * 2

        for m_code, m_name in [("KOSPI", "코스피"), ("KOSDAQ", "코스닥")]:
            for page in range(1, pages_needed + 1):
                step_cnt += 1
                p_bar.progress(int(step_cnt / total_steps * 20))
                status.text(f"2/3단계: {m_name} 시가총액 상위 종목 수집 중... ({step_cnt}/{total_steps})")
                url = f"https://m.stock.naver.com/api/stocks/marketValue/{m_code}?page={page}&pageSize=100"
                try:
                    res = requests.get(url, headers=HEADERS, timeout=5)
                    if res.status_code == 200:
                        for s in res.json().get("stocks", []):
                            code = s.get("itemCode", "")
                            mkt_cap = parse_num(s.get("marketValue")) or 0
                            if len(code) == 6 and code.isdigit() and mkt_cap >= 1000:
                                candidates_v.append({
                                    "시장": m_name, "종목코드": code,
                                    "종목명": s.get("stockName", ""),
                                    "현재가": int(parse_num(s.get("closePrice")) or 0)
                                })
                except Exception:
                    continue

        def evaluate_merr_sandtiger(item):
            code = item["종목코드"]
            try:
                r1 = requests.get(f"https://m.stock.naver.com/api/stock/{code}/integration", headers=HEADERS, timeout=4)
                if r1.status_code != 200:
                    return None
                d1 = r1.json()

                per, est_per, pbr, div_rate, high_52w = None, None, None, 0.0, None
                for info in d1.get("totalInfos", []):
