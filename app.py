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
    page_title="통합 퀀트 AI 스캐너",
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

def calc_kelly_allocation(total_capital, win_prob_pct, tp_pct, sl_pct, kelly_fraction=0.5, max_cap_ratio=0.25):
    if sl_pct <= 0:
        return 0.0, 0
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
    df["KOSPI_Above_MA25"] = (raw["^KS11"] > raw["^KS11"].rolling(25).mean()).astype(int)
    df["KOSPI_Above_MA75"] = (raw["^KS11"] > raw["^KS11"].rolling(75).mean()).astype(int)
    df["KOSDAQ_Ret_5d"] = raw["^KQ11"].pct_change(5)
    df["KOSDAQ_Above_MA25"] = (raw["^KQ11"] > raw["^KQ11"].rolling(25).mean()).astype(int)
    df["VIX_Level"] = raw["^VIX"]
    df["USDKRW_Ret_5d"] = raw["KRW=X"].pct_change(5)
    df["USDKRW_Price"] = raw["KRW=X"]
    return df.dropna()

st.title("📈 올인원 주식 AI 퀀트 스캐너")
st.caption(f"기준일: {datetime.today().strftime('%Y-%m-%d')} | 단타 슈팅 × 테스타(5·25·75일선) × 메르·샌드타이거")

with st.expander("💰 내 투자원금 및 켈리 공식(리스크 관리) 설정", expanded=True):
    c_cap1, c_cap2, c_cap3 = st.columns(3)
    with c_cap1:
        total_cash = st.number_input("총 투자 원금 (원)", min_value=1000000, max_value=1000000000, value=10000000, step=1000000)
    with c_cap2:
        kelly_mode = st.selectbox("켈리 비중 강도", ["하프 켈리 (0.5배 · 권장)", "쿼터 켈리 (0.25배 · 보수적)", "풀 켈리 (1.0배 · 공격적)"], index=0)
    with c_cap3:
        crash_guard = st.checkbox("약세장 매수 자동 잠금 (VIX≥25)", value=True)

    k_frac = 0.5 if "하프" in kelly_mode else (0.25 if "쿼터" in kelly_mode else 1.0)

tab1, tab2, tab3, tab4 = st.tabs([
    "⚡ 단타 슈팅 AI",
    "🎯 테스타(5·25·75일선)",
    "💎 메르·샌드타이거",
    "🛡️ 승률법칙 백테스트"
])

# ==============================================================================
# [탭 1] 단타 슈팅 AI + 하프 켈리 (손익비 2:1 고정: 익절 +4% / 손절 -2%)
# ==============================================================================
with tab1:
    st.markdown("**거래량 급증 · 이평선 지지 · 강한 양봉 · 시황 AI** 예측 승률에 **손익비 2:1(+4% 익절 / -2% 손절) 켈리 공식**을 결합했습니다.")
    c1, c2 = st.columns(2)
    with c1:
        scan_limit = st.slider("스캔 종목 수 (유동성 상위)", min_value=60, max_value=240, value=120, step=30, key="sl_short")
    with c2:
        strict_mode = st.selectbox("필터 강도", ["완화 모드 (추천 후보 다수)", "엄격 모드 (강한 급등주만)"], index=0, key="sb_short")

    vol_cut = 1.1 if "완화" in strict_mode else 1.5
    body_cut = 0.002 if "완화" in strict_mode else 0.01
    strength_cut = 0.50 if "완화" in strict_mode else 0.70

    if st.button("🚀 단타 슈팅 × 켈리 스캔 시작", type="primary", key="btn_short"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        status_text.text("1/3단계: 코스피·코스닥·VIX 시황 분석 중...")
        macro_df = load_macro_data()
        latest_m = macro_df.iloc[-1]
        is_danger_market = (latest_m["KOSPI_Above_MA75"] == 0) and (float(latest_m["VIX_Level"]) >= 25.0)

        if crash_guard and is_danger_market:
            st.error("🚨 [하락장 방어막 발동] 공포장(VIX≥25) 구간이므로 단타 진입 비중이 0%로 잠금 처리됩니다.")

        status_text.text("2/3단계: 거래 활발 종목 일괄 다운로드 중...")
        candidates = []
        half_limit = scan_limit // 2
        for m_code, m_name, suffix in [("KOSPI", "코스피", ".KS"), ("KOSDAQ", "코스닥", ".KQ")]:
            url = f"https://m.stock.naver.com/api/stocks/marketValue/{m_code}?page=1&pageSize={half_limit}"
            try:
                res = requests.get(url, headers=HEADERS, timeout=5)
                if res.status_code == 200:
                    for s in res.json().get("stocks", []):
                        code = s.get("itemCode", "")
                        if len(code) == 6 and code.isdigit():
                            candidates.append({
                                "시장": m_name, "종목코드": code,
                                "종목명": s.get("stockName", ""), "yf_ticker": f"{code}{suffix}"
                            })
            except Exception:
                pass

        ticker_list = [c["yf_ticker"] for c in candidates]
        bulk_data = yf.download(ticker_list, period="2y", group_by="ticker", progress=False, threads=True)

        features = [
            "Vol_Ratio_5", "Vol_Ratio_20",
            "Disparity_5", "Disparity_20", "MA5_MA20_Gap", "MA_Align_Score",
            "Body_Return", "Close_Strength", "Upper_Shadow_Ratio", "Volatility",
            "KOSPI_Ret_5d", "KOSPI_Above_MA25", "KOSDAQ_Ret_5d", "KOSDAQ_Above_MA25", "VIX_Level"
        ]
        results = []
        total = max(len(candidates), 1)
        tp_s, sl_s = 0.04, 0.02

        for idx, item in enumerate(candidates, 1):
            progress_bar.progress(int(idx / total * 100))
            if idx % 15 == 0 or idx == total:
                status_text.text(f"3/3단계: AI 슈팅 확률 & 켈리 비중 계산 중... ({idx}/{total})")

            try:
                df = bulk_data[item["yf_ticker"]].dropna().copy()
                if len(df) < 100:
                    continue

                df["Vol_Ratio_5"] = df["Volume"] / df["Volume"].rolling(5).mean()
                df["Vol_Ratio_20"] = df["Volume"] / df["Volume"].rolling(20).mean()
                df["Trading_Value_Eok"] = (df["Close"] * df["Volume"]) / 100000000

                df["MA5"] = df["Close"].rolling(5).mean()
                df["MA20"] = df["Close"].rolling(20).mean()
                df["MA60"] = df["Close"].rolling(60).mean()
                df["Disparity_5"] = df["Close"] / df["MA5"] - 1
                df["Disparity_20"] = df["Close"] / df["MA20"] - 1
                df["MA5_MA20_Gap"] = df["MA5"] / df["MA20"] - 1
                df["MA_Align_Score"] = (
                    (df["Close"] > df["MA5"]).astype(int) +
                    (df["MA5"] > df["MA20"]).astype(int) +
                    (df["MA20"] > df["MA60"]).astype(int)
                )

                candle_range = (df["High"] - df["Low"]).replace(0, np.nan)
                df["Body_Return"] = (df["Close"] - df["Open"]) / df["Open"]
                df["Close_Strength"] = (df["Close"] - df["Low"]) / candle_range
                df["Upper_Shadow_Ratio"] = (df["High"] - np.maximum(df["Open"], df["Close"])) / candle_range
                df["Volatility"] = candle_range / df["Close"]
                df = df.join(macro_df).ffill()

                latest = df.iloc[-1]
                if pd.isna(latest["Vol_Ratio_20"]) or pd.isna(latest["Close_Strength"]):
                    continue

                if not (
                    latest["Trading_Value_Eok"] >= 50 and
                    latest["Vol_Ratio_20"] >= vol_cut and
                    latest["Body_Return"] > body_cut and
                    latest["Close_Strength"] >= strength_cut and
                    latest["Close"] > latest["MA20"]
                ):
                    continue

                df["Target"] = ((df["High"].shift(-1) / df["Close"] - 1) >= 0.02).astype(int)
                df_clean = df.dropna(subset=features + ["Target"]).iloc[:-1].copy()
                if len(df_clean) < 120 or df_clean["Target"].nunique() < 2:
                    continue

                model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=3, num_leaves=8, random_state=42, verbose=-1)
                model.fit(df_clean[features], df_clean["Target"])
                shoot_prob = round(model.predict_proba(df[features].iloc[[-1]])[0][1] * 100, 1)

                if crash_guard and is_danger_market:
                    k_ratio, k_amt = 0.0, 0
                else:
                    k_ratio, k_amt = calc_kelly_allocation(total_cash, shoot_prob, tp_s, sl_s, kelly_fraction=k_frac)

                cur_p = int(latest["Close"])
                results.append({
                    "슈팅확률(%)": shoot_prob,
                    "켈리비중(%)": k_ratio,
                    "권장매수금": f"{k_amt:,}원",
                    "종목명": item["종목명"],
                    "종목코드": item["종목코드"],
                    "현재가": f"{cur_p:,}원",
                    "익절가(+4%)": f"{int(cur_p * 1.04):,}원",
                    "손절가(-2%)": f"{int(cur_p * 0.98):,}원",
                    "거래량배수": round(latest["Vol_Ratio_20"], 2),
                    "캔들강도": round(latest["Close_Strength"], 2)
                })
            except Exception:
                continue

        status_text.empty()
        progress_bar.empty()

        if not results:
            st.warning("현재 필터 조건에 부합하는 단타 종목이 없습니다.")
        else:
            res_df = pd.DataFrame(results).sort_values(by=["슈팅확률(%)", "거래량배수"], ascending=[False, False])
            st.success(f"총 {len(res_df)}개의 단타 유망 종목과 켈리 매수 비중이 계산되었습니다!")
            st.dataframe(res_df, use_container_width=True, hide_index=True)

            csv_data = res_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button("📥 단타 추천 엑셀(CSV) 저장", data=csv_data, file_name=f"단타_켈리통합_{datetime.today().strftime('%Y%m%d')}.csv")

# ==============================================================================
# [탭 2] 테스타(Testa) 주식 고르기 (5일 · 25일 · 75일 이동평균선 세팅)
# ==============================================================================
with tab2:
    st.markdown("**① 거래대금 300억↑ · ② 52주 신고가 근접 · ③ 5·25·75일선 정배열 · ④ 25일선 기준 손절선**으로 주도주를 선별합니다.")
    tc1, tc2, tc3 = st.columns(3)
    with tc1:
        t_scan_limit = st.slider("스캔 종목 수 (거래상위)", min_value=60, max_value=240, value=120, step=30, key="sl_testa")
    with tc2:
        min_trade_eok = st.slider("최소 당일 거래대금 (억 원)", min_value=100, max_value=1000, value=300, step=100, key="sl_eok")
    with tc3:
        high_gap_limit = st.slider("52주 최고가 대비 허용 이격 (%)", min_value=-25, max_value=-3, value=-12, step=1, key="sl_gap")

    if st.button("🎯 테스타(5·25·75일선) 주도주 스캔 시작", type="primary", key="btn_testa"):
        p_bar = st.progress(0)
        status = st.empty()

        status.text("1/3단계: 시장 분위기(코스피·코스닥 25일선·VIX) 점검 중...")
        macro_df = load_macro_data()
        latest_m = macro_df.iloc[-1]
        is_danger_market = (latest_m["KOSPI_Above_MA75"] == 0) and (float(latest_m["VIX_Level"]) >= 25.0)

        m1, m2, m3 = st.columns(3)
        m1.metric("코스피 25일선", "위 (추세양호)" if latest_m["KOSPI_Above_MA25"] == 1 else "아래 (주의)")
        m2.metric("코스닥 25일선", "위 (추세양호)" if latest_m["KOSDAQ_Above_MA25"] == 1 else "아래 (주의)")
        m3.metric("VIX 공포지수", f"{float(latest_m['VIX_Level']):.1f}")

        if crash_guard and is_danger_market:
            st.error("🚨 [테스타 약세장 원칙 발동] 지수 75일선 하회 + 공포지수 급등 구간입니다. 신규 진입 비중을 0%로 제한합니다.")

        status.text("2/3단계: 코스피·코스닥 유동성 상위 종목 일괄 조회 중...")
        candidates = []
        half_limit = t_scan_limit // 2
        for m_code, m_name, suffix in [("KOSPI", "코스피", ".KS"), ("KOSDAQ", "코스닥", ".KQ")]:
            url = f"https://m.stock.naver.com/api/stocks/marketValue/{m_code}?page=1&pageSize={half_limit}"
            try:
                res = requests.get(url, headers=HEADERS, timeout=5)
                if res.status_code == 200:
                    for s in res.json().get("stocks", []):
                        code = s.get("itemCode", "")
                        if len(code) == 6 and code.isdigit():
                            candidates.append({
                                "시장": m_name, "종목코드": code,
                                "종목명": s.get("stockName", ""), "yf_ticker": f"{code}{suffix}"
                            })
            except Exception:
                pass

        ticker_list = [c["yf_ticker"] for c in candidates]
        bulk_data = yf.download(ticker_list, period="2y", group_by="ticker", progress=False, threads=True)

        features = [
            "Vol_Ratio_5", "Vol_Ratio_25", "From_52W_High",
            "Disparity_5", "Disparity_25", "MA5_MA25_Gap", "MA_Align_Score",
            "Body_Return", "Close_Strength", "Volatility",
            "KOSPI_Ret_5d", "KOSPI_Above_MA25", "KOSDAQ_Ret_5d", "KOSDAQ_Above_MA25", "VIX_Level"
        ]

        testa_results = []
        total = max(len(candidates), 1)

        for idx, item in enumerate(candidates, 1):
            p_bar.progress(int(idx / total * 100))
            if idx % 15 == 0 or idx == total:
                status.text(f"3/3단계: 5·25·75일선 정배열·신고가·손절선 분석 중... ({idx}/{total})")

            try:
                df = bulk_data[item["yf_ticker"]].dropna().copy()
                if len(df) < 120:
                    continue

                df["Trading_Value_Eok"] = (df["Close"] * df["Volume"]) / 100000000
                df["Vol_Ratio_5"] = df["Volume"] / df["Volume"].rolling(5).mean()
                df["Vol_Ratio_25"] = df["Volume"] / df["Volume"].rolling(25).mean()

                df["High_52W"] = df["High"].rolling(250, min_periods=75).max()
                df["From_52W_High"] = (df["Close"] / df["High_52W"] - 1) * 100
                df["MA5"] = df["Close"].rolling(5).mean()
                df["MA25"] = df["Close"].rolling(25).mean()
                df["MA75"] = df["Close"].rolling(75).mean()

                df["Disparity_5"] = df["Close"] / df["MA5"] - 1
                df["Disparity_25"] = df["Close"] / df["MA25"] - 1
                df["MA5_MA25_Gap"] = df["MA5"] / df["MA25"] - 1
                df["MA_Align_Score"] = (
                    (df["Close"] > df["MA5"]).astype(int) +
                    (df["MA5"] > df["MA25"]).astype(int) +
                    (df["MA25"] > df["MA75"]).astype(int)
                )

                candle_range = (df["High"] - df["Low"]).replace(0, np.nan)
                df["Body_Return"] = (df["Close"] - df["Open"]) / df["Open"]
                df["Close_Strength"] = (df["Close"] - df["Low"]) / candle_range
                df["Volatility"] = candle_range / df["Close"]
                df["Low_5d"] = df["Low"].rolling(5).min()
                df = df.join(macro_df).ffill()

                latest = df.iloc[-1]
                if pd.isna(latest["Vol_Ratio_25"]) or pd.isna(latest["Close_Strength"]) or pd.isna(latest["MA75"]):
                    continue

                if not (
                    latest["Trading_Value_Eok"] >= min_trade_eok and
                    latest["Vol_Ratio_25"] >= 1.3 and
                    latest["From_52W_High"] >= high_gap_limit and
                    latest["Close"] > latest["MA5"] and
                    latest["MA5"] > latest["MA25"] and
                    latest["Body_Return"] > 0 and
                    latest["Close_Strength"] >= 0.55
                ):
                    continue

                cur_p = float(latest["Close"])
                raw_stop = max(float(latest["Low_5d"]), float(latest["MA25"]))
                sl_pct = (cur_p - raw_stop) / cur_p
                sl_pct = min(max(sl_pct, 0.015), 0.045)
                tp_pct = sl_pct * 2.0

                df["Target"] = ((df["High"].rolling(3).max().shift(-3) / df["Close"] - 1) >= tp_pct).astype(int)
                df_clean = df.dropna(subset=features + ["Target"]).iloc[:-3].copy()
                if len(df_clean) < 120 or df_clean["Target"].nunique() < 2:
                    continue

                model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=3, num_leaves=8, random_state=42, verbose=-1)
                model.fit(df_clean[features], df_clean["Target"])
                win_prob = round(model.predict_proba(df[features].iloc[[-1]])[0][1] * 100, 1)

                t_score = 0
                if latest["Trading_Value_Eok"] >= 1000:
                    t_score += 3
                elif latest["Trading_Value_Eok"] >= 500:
                    t_score += 2
                else:
                    t_score += 1

                if latest["From_52W_High"] >= -3.0:
                    t_score += 3
                elif latest["From_52W_High"] >= -7.0:
                    t_score += 2
                else:
                    t_score += 1

                if latest["MA_Align_Score"] == 3:
                    t_score += 2
                if latest["Vol_Ratio_25"] >= 2.0:
                    t_score += 2

                if crash_guard and is_danger_market:
                    k_ratio, k_amt = 0.0, 0
                else:
                    k_ratio, k_amt = calc_kelly_allocation(total_cash, win_prob, tp_pct, sl_pct, kelly_fraction=k_frac)

                ma_label = "5>25>75 완전정배열" if latest["MA_Align_Score"] == 3 else "5>25 단기돌파"

                testa_results.append({
                    "테스타점수": t_score,
                    "AI승률(%)": win_prob,
                    "켈리비중(%)": k_ratio,
                    "권장매수금": f"{k_amt:,}원",
                    "종목명": item["종목명"],
                    "종목코드": item["종목코드"],
                    "현재가": f"{int(cur_p):,}원",
                    "이평선배열": ma_label,
                    "거래대금(억)": int(latest["Trading_Value_Eok"]),
                    "신고가이격(%)": round(latest["From_52W_High"], 1),
                    "1차목표가": f"{int(cur_p * (1 + tp_pct)):,}원 (+{tp_pct*100:.1f}%)",
                    "손절선(25일선기준)": f"{int(cur_p * (1 - sl_pct)):,}원 (-{sl_pct*100:.1f}%)"
                })
            except Exception:
                continue

        status.empty()
        p_bar.empty()

        if not testa_results:
            st.warning("오늘 테스타(5·25·75일선 정배열 + 대금 300억↑ + 신고가 근접) 조건을 통과한 주도주가 없습니다.")
        else:
            df_t = pd.DataFrame(testa_results).sort_values(by=["테스타점수", "거래대금(억)"], ascending=[False, False])
            st.success(f"총 {len(df_t)}개의 테스타형(5·25·75일선) 시장 주도주를 포착했습니다!")
            st.dataframe(df_t, use_container_width=True, hide_index=True)

            csv_t = df_t.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button("📥 테스타 주도주 엑셀(CSV) 저장", data=csv_t, file_name=f"테스타_5_25_75_{datetime.today().strftime('%Y%m%d')}.csv")

# ==============================================================================
# [탭 3] 메르·샌드타이거 가치·배당주
# ==============================================================================
with tab3:
    st.markdown("**영업이익률(OPM) 추이 · 외국인 지분율 변화 · 배당성향 · 재무안정**을 결합한 중장기 가치·모멘텀 발굴기입니다.")
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        base_min_div = st.slider("최소 배당수익률 (%)", min_value=1.0, max_value=6.0, value=3.0, step=0.5, key="sl_div")
    with col_s2:
        scan_scope = st.slider("스캔 종목 범위 (시총 상위)", min_value=100, max_value=500, value=200, step=100, key="sl_val")

    if st.button("🔍 메르·샌드타이거 가치주 발굴 시작", type="primary", key="btn_merr_val"):
        p_bar2 = st.progress(0)
        status2 = st.empty()

        candidates_v = []
        pages_needed = max(1, (scan_scope // 2) // 100)
        for m_code, m_name in [("KOSPI", "코스피"), ("KOSDAQ", "코스닥")]:
            for page in range(1, pages_needed + 1):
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

        def eval_value(item):
            code = item["종목코드"]
            try:
                r1 = requests.get(f"https://m.stock.naver.com/api/stock/{code}/integration", headers=HEADERS, timeout=4)
                if r1.status_code != 200:
                    return None
                d1 = r1.json()

                per, est_per, pbr, div_rate = None, None, None, 0.0
                for info in d1.get("totalInfos", []):
                    k = info.get("key", "").replace(" ", "")
                    v = parse_num(info.get("value"))
                    if k == "PER":
                        per = v
                    elif "추정PER" in k or "미래PER" in k:
                        est_per = v
                    elif k == "PBR":
                        pbr = v
                    elif "배당수익률" in k and v is not None:
                        div_rate = v

                target_per = est_per if (est_per is not None and est_per > 0) else per
                if div_rate < base_min_div or target_per is None or target_per <= 0 or target_per > 18.0:
                    return None

                trends = d1.get("dealTrendInfos", [])[:5]
                frgn_5d = sum(int(parse_num(t.get("foreignerPureBuyQuant")) or 0) for t in trends)
                orgn_5d = sum(int(parse_num(t.get("organPureBuyQuant")) or 0) for t in trends)
                f_now = parse_num(trends[0].get("foreignerHoldRatio")) if len(trends) >= 1 else None
                f_prev = parse_num(trends[-1].get("foreignerHoldRatio")) if len(trends) >= 2 else None
                f_diff = round(f_now - f_prev, 2) if (f_now is not None and f_prev is not None) else 0.0

                r2 = requests.get(f"https://m.stock.naver.com/api/stock/{code}/finance/annual", headers=HEADERS, timeout=4)
                if r2.status_code != 200:
                    return None
                metrics = {}
                for row in r2.json().get("financeInfo", {}).get("rowList", []):
                    cols = row.get("columns", {})
                    metrics[row.get("title", "")] = [
                        parse_num(cols[k].get("value")) for k in sorted(cols.keys())
                        if "(E)" not in k and parse_num(cols[k].get("value")) is not None
                    ]

                ni_list = metrics.get("당기순이익", [])
                opm_list = metrics.get("영업이익률", [])
                debt_list = metrics.get("부채비율", [])
                payout_list = metrics.get("배당성향", [])

                if not ni_list or ni_list[-1] <= 0:
                    return None

                score = 2 if (len(ni_list) >= 3 and all(x > 0 for x in ni_list[-3:])) else 1
                if target_per <= 10.0:
                    score += 2
                if pbr and pbr <= 1.0:
                    score += 1
                if debt_list and debt_list[-1] <= 100.0:
                    score += 1
                latest_opm = round(opm_list[-1], 1) if opm_list else 0.0
                if len(opm_list) >= 2 and opm_list[-1] >= opm_list[-2]:
                    score += 2 if opm_list[-1] >= 10.0 else 1
                if f_diff >= 0.05:
                    score += 2
                if frgn_5d > 0 and orgn_5d > 0:
                    score += 2
                latest_payout = round(payout_list[-1], 1) if payout_list else 0.0
                if latest_payout >= 25.0:
                    score += 1

                return {
                    "종합점수": score, "종목명": item["종목명"], "종목코드": code,
                    "현재가": f"{item['현재가']:,}원", "배당률(%)": round(div_rate, 2),
                    "영업이익률(%)": latest_opm, "외인지분변화": f"{f_diff:+.2f}%p",
                    "배당성향(%)": latest_payout, "PER": round(target_per, 2)
                }
            except Exception:
                return None

        fund_list = []
        total_v = max(len(candidates_v), 1)
        done_v = 0
        with ThreadPoolExecutor(max_workers=15) as executor:
            futures = [executor.submit(eval_value, it) for it in candidates_v]
            for f in as_completed(futures):
                done_v += 1
                p_bar2.progress(int(done_v / total_v * 100))
                status2.text(f"재무·OPM·외인지분변화 정밀 분석 중... ({done_v}/{total_v})")
                r = f.result()
                if r:
                    fund_list.append(r)

        status2.empty()
        p_bar2.empty()
        if not fund_list:
            st.warning("조건을 통과한 종목이 없습니다.")
        else:
            df_v = pd.DataFrame(fund_list).sort_values(by=["종합점수", "배당률(%)"], ascending=[False, False]).head(15)
            st.dataframe(df_v, use_container_width=True, hide_index=True)

# ==============================================================================
# [탭 4] 켈리 공식 + 손익비 + 시황 필터 백테스팅 시뮬레이터
# ==============================================================================
with tab4:
    st.markdown("**켈리 비중 + 손익비 2:1 + 약세장(75일선 하회) 진입 금지** 원칙의 과거 2년 실전 검증 시뮬레이터입니다.")
    b1, b2, b3 = st.columns(3)
    with b1:
        bt_code = st.text_input("검증할 종목코드 (6자리)", value="267260")
    with b2:
        bt_market = st.selectbox("시장 구분", ["코스피 (.KS)", "코스닥 (.KQ)"], index=0)
    with b3:
        bt_tp = st.slider("목표 익절률 (%)", min_value=2.0, max_value=12.0, value=6.0, step=1.0)
    bt_sl = bt_tp / 2.0

    if st.button("📊 2년 과거 수익률 백테스팅 실행", type="primary", key="btn_bt"):
        suffix = ".KS" if "코스피" in bt_market else ".KQ"
        yf_sym = f"{bt_code.strip()}{suffix}"

        with st.spinner(f"{yf_sym} 과거 데이터 시뮬레이션 중..."):
            macro_df = load_macro_data()
            df_b = yf.download(yf_sym, period="3y", progress=False)
            if isinstance(df_b.columns, pd.MultiIndex):
                df_b.columns = df_b.columns.get_level_values(0)

            if len(df_b) < 250:
                st.error("종목코드를 다시 확인해 주세요.")
            else:
                df_b["Ret1"] = df_b["Close"].pct_change(1)
                df_b["Ret5"] = df_b["Close"].pct_change(5)
                df_b["Disp25"] = df_b["Close"] / df_b["Close"].rolling(25).mean() - 1
                df_b["Vol_Ratio"] = df_b["Volume"] / df_b["Volume"].rolling(25).mean()
                df_b = df_b.join(macro_df[["KOSPI_Ret_5d", "KOSPI_Above_MA75", "VIX_Level"]]).ffill()

                df_b["Target"] = ((df_b["High"].rolling(5).max().shift(-5) / df_b["Close"] - 1) >= (bt_tp / 100.0)).astype(int)
                feats_b = ["Ret1", "Ret5", "Disp25", "Vol_Ratio", "KOSPI_Ret_5d", "KOSPI_Above_MA75", "VIX_Level"]
                clean_b = df_b.dropna(subset=feats_b + ["Target"]).iloc[:-5].copy()

                split_idx = int(len(clean_b) * 0.5)
                train_b = clean_b.iloc[:split_idx]
                test_b = clean_b.iloc[split_idx:].copy()

                clf = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=3, random_state=42, verbose=-1)
                clf.fit(train_b[feats_b], train_b["Target"])
                test_b["Pred_Prob"] = clf.predict_proba(test_b[feats_b])[:, 1] * 100

                equity = float(total_cash)
                equity_curve = []
                trades = 0
                wins = 0

                i = 0
                while i < len(test_b) - 5:
                    row = test_b.iloc[i]
                    prob = row["Pred_Prob"]
                    is_bad_mkt = (row["KOSPI_Above_MA75"] == 0) and (row["VIX_Level"] >= 25.0)

                    if crash_guard and is_bad_mkt:
                        ratio, bet_amt = 0.0, 0
                    else:
                        ratio, bet_amt = calc_kelly_allocation(equity, prob, bt_tp / 100.0, bt_sl / 100.0, kelly_fraction=k_frac)

                    if bet_amt > 0:
                        trades += 1
                        entry_p = row["Close"]
                        future_window = test_b.iloc[i+1 : i+6]
                        hit_tp = (future_window["High"] >= entry_p * (1 + bt_tp / 100.0)).any()
                        hit_sl = (future_window["Low"] <= entry_p * (1 - bt_sl / 100.0)).any()

                        if hit_sl and not hit_tp:
                            pnl = -bet_amt * (bt_sl / 100.0)
                        elif hit_tp:
                            pnl = bet_amt * (bt_tp / 100.0)
                            wins += 1
                        else:
                            exit_p = future_window["Close"].iloc[-1]
                            pnl = bet_amt * (exit_p / entry_p - 1)
                            if pnl > 0:
                                wins += 1

                        equity += pnl
                        i += 5
                    else:
                        i += 1
                    equity_curve.append({"날짜": row.name, "계좌잔고": int(equity)})

                total_ret = (equity / total_cash - 1) * 100
                win_rate = (wins / trades * 100) if trades > 0 else 0.0

                r1, r2, r3, r4 = st.columns(4)
                r1.metric("최종 계좌 잔고", f"{int(equity):,}원", f"{total_ret:+.1f}%")
                r2.metric("총 매매 횟수", f"{trades}회")
                r3.metric("실전 승률", f"{win_rate:.1f}%")
                r4.metric("적용 켈리 모드", kelly_mode.split("(")[0].strip())

                if equity_curve:
                    eq_df = pd.DataFrame(equity_curve).set_index("날짜")
                    st.line_chart(eq_df["계좌잔고"])
