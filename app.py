import streamlit as st
import requests
from bs4 import BeautifulSoup
import pandas as pd
import numpy as np
import yfinance as yf
import lightgbm as lgb
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import warnings

warnings.filterwarnings("ignore")

# 모바일 화면 최적화 페이지 설정
st.set_page_config(
    page_title="나만의 주식 AI 스캐너",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# 모바일 가독성 향상 스타일
st.markdown("""
<style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    h1 { font-size: 1.5rem !important; }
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

st.title("📈 주식 AI 종목 발굴기")
st.caption(f"기준일: {datetime.today().strftime('%Y-%m-%d')} | 모바일·PC 겸용")

tab1, tab2 = st.tabs(["⚡ 단타 슈팅 AI", "💎 가치·배당주 AI"])

# ==============================================================================
# [탭 1] 단타 추천 (거래량 + 시황 + 이동평균선 + 캔들 + LightGBM)
# ==============================================================================
with tab1:
    st.markdown("**거래량 급증 · 이평선 정배열 · 강한 양봉 · 시황**을 학습해 내일 **+2% 이상 슈팅 확률**을 예측합니다.")
    scan_limit = st.slider("스캔 종목 수 (유동성 상위 기준)", min_value=60, max_value=300, value=150, step=30)

    if st.button("🚀 단타 유망주 스캔 시작", type="primary", key="btn_short"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        # 1. 시황 수집
        status_text.text("1/3단계: 코스피·코스닥·VIX 시황 분석 중...")
        macro_raw = yf.download(["^KS11", "^KQ11", "^VIX"], start="2021-01-01", progress=False)["Close"].ffill()
        macro_df = pd.DataFrame(index=macro_raw.index)
        macro_df["KOSPI_Ret_5d"] = macro_raw["^KS11"].pct_change(5)
        macro_df["KOSPI_Above_MA20"] = (macro_raw["^KS11"] > macro_raw["^KS11"].rolling(20).mean()).astype(int)
        macro_df["KOSDAQ_Ret_5d"] = macro_raw["^KQ11"].pct_change(5)
        macro_df["KOSDAQ_Above_MA20"] = (macro_raw["^KQ11"] > macro_raw["^KQ11"].rolling(20).mean()).astype(int)
        macro_df["VIX_Level"] = macro_raw["^VIX"]

        col1, col2, col3 = st.columns(3)
        col1.metric("코스피 추세", "20일선 위" if macro_df["KOSPI_Above_MA20"].iloc[-1] == 1 else "20일선 아래")
        col2.metric("코스닥 추세", "20일선 위" if macro_df["KOSDAQ_Above_MA20"].iloc[-1] == 1 else "20일선 아래")
        col3.metric("VIX 공포지수", f"{macro_df['VIX_Level'].iloc[-1]:.1f}")

        # 2. 유동성 상위 종목 목록 수집
        status_text.text("2/3단계: 코스피·코스닥 거래 활발 종목 수집 중...")
        candidates = []
        half_limit = scan_limit // 2
        for m_code, m_name, suffix in [("KOSPI", "코스피", ".KS"), ("KOSDAQ", "코스닥", ".KQ")]:
            url = f"https://m.stock.naver.com/api/stocks/marketValue/{m_code}?page=1&pageSize={half_limit}"
            res = requests.get(url, headers=HEADERS, timeout=10)
            if res.status_code == 200:
                for s in res.json().get("stocks", []):
                    code = s.get("itemCode", "")
                    if len(code) == 6 and code.isdigit():
                        candidates.append({
                            "시장": m_name, "종목코드": code,
                            "종목명": s.get("stockName", ""), "yf_ticker": f"{code}{suffix}"
                        })

        # 3. 개별 종목 분석 및 AI 예측
        features = [
            "Vol_Ratio_5", "Vol_Ratio_20",
            "Disparity_5", "Disparity_20", "MA5_MA20_Gap", "MA_Align_Score",
            "Body_Return", "Close_Strength", "Upper_Shadow_Ratio", "Volatility",
            "KOSPI_Ret_5d", "KOSPI_Above_MA20", "KOSDAQ_Ret_5d", "KOSDAQ_Above_MA20", "VIX_Level"
        ]
        results = []
        total = len(candidates)

        for idx, item in enumerate(candidates, 1):
            progress_bar.progress(int(idx / total * 100))
            if idx % 15 == 0 or idx == total:
                status_text.text(f"3/3단계: 거래량·캔들·AI 슈팅 확률 계산 중... ({idx}/{total})")

            try:
                df = yf.download(item["yf_ticker"], start="2021-01-01", progress=False)
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                if len(df) < 120:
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
                    latest["Trading_Value_Eok"] >= 100 and
                    latest["Vol_Ratio_20"] >= 1.3 and
                    latest["Body_Return"] > 0.005 and
                    latest["Close_Strength"] >= 0.60 and
                    latest["Close"] > latest["MA20"]
                ):
                    continue

                df["Target"] = ((df["High"].shift(-1) / df["Close"] - 1) >= 0.02).astype(int)
                df_clean = df.dropna(subset=features + ["Target"]).iloc[:-1].copy()
                if len(df_clean) < 150 or df_clean["Target"].nunique() < 2:
                    continue

                model = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=3, num_leaves=8, random_state=42, verbose=-1)
                model.fit(df_clean[features], df_clean["Target"])
                shoot_prob = model.predict_proba(df[features].iloc[[-1]])[0][1] * 100

                results.append({
                    "슈팅확률(%)": round(shoot_prob, 1),
                    "종목명": item["종목명"],
                    "종목코드": item["종목코드"],
                    "현재가": f"{int(latest['Close']):,}원",
                    "당일양봉(%)": round(latest["Body_Return"] * 100, 2),
                    "거래량배수": round(latest["Vol_Ratio_20"], 2),
                    "캔들강도": round(latest["Close_Strength"], 2),
                    "이평선": "완전정배열" if latest["MA_Align_Score"] == 3 else "단기상승"
                })
            except Exception:
                continue

        status_text.empty()
        progress_bar.empty()

        if not results:
            st.warning("오늘 단타 조건(거래량 급증 + 강한 양봉 + 이평선 지지)에 부합하는 종목이 없습니다.")
        else:
            res_df = pd.DataFrame(results).sort_values(by=["슈팅확률(%)", "거래량배수"], ascending=[False, False])
            st.success(f"총 {len(res_df)}개의 단타 유망 종목을 찾았습니다!")
            st.dataframe(res_df, use_container_width=True, hide_index=True)

            csv_data = res_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button("📥 엑셀(CSV) 파일로 저장", data=csv_data, file_name=f"단타추천_{datetime.today().strftime('%Y%m%d')}.csv")

# ==============================================================================
# [탭 2] 가치·배당주 + AI 상승확률 통합 분석 (《주식공부 5일완성》 기준)
# ==============================================================================
with tab2:
    st.markdown("**배당 3% 이상 · 저PER · 저PBR · 재무안정 · 수급** 합격 종목을 추린 뒤 AI 상승 확률을 계산합니다.")
    min_div = st.slider("최소 배당수익률 (%)", min_value=2.0, max_value=7.0, value=3.0, step=0.5)

    if st.button("🔍 우량 배당주 + AI 통합 분석 시작", type="primary", key="btn_value"):
        progress_bar2 = st.progress(0)
        status_text2 = st.empty()

        status_text2.text("1/3단계: 코스피·코스닥 시총 1,000억 이상 종목 수집 중...")