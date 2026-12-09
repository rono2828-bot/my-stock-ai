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
    page_title="나만의 주식 AI 스캐너",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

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
    scan_limit = st.slider("스캔 종목 수 (유동성 상위 기준)", min_value=60, max_value=300, value=120, step=30)

    if st.button("🚀 단타 유망주 스캔 시작", type="primary", key="btn_short"):
        progress_bar = st.progress(0)
        status_text = st.empty()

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

        status_text.text("2/3단계: 거래 활발 종목 수집 중...")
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

        features = [
            "Vol_Ratio_5", "Vol_Ratio_20",
            "Disparity_5", "Disparity_20", "MA5_MA20_Gap", "MA_Align_Score",
            "Body_Return", "Close_Strength", "Upper_Shadow_Ratio", "Volatility",
            "KOSPI_Ret_5d", "KOSPI_Above_MA20", "KOSDAQ_Ret_5d", "KOSDAQ_Above_MA20", "VIX_Level"
        ]
        results = []
        total = max(len(candidates), 1)

        for idx, item in enumerate(candidates, 1):
            progress_bar.progress(int(idx / total * 100))
            if idx % 10 == 0 or idx == total:
                status_text.text(f"3/3단계: AI 슈팅 확률 계산 중... ({idx}/{total})")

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
            st.warning("오늘 단타 조건에 부합하는 종목이 없습니다.")
        else:
            res_df = pd.DataFrame(results).sort_values(by=["슈팅확률(%)", "거래량배수"], ascending=[False, False])
            st.success(f"총 {len(res_df)}개의 단타 유망 종목을 찾았습니다!")
            st.dataframe(res_df, use_container_width=True, hide_index=True)

            csv_data = res_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button("📥 엑셀(CSV) 파일로 저장", data=csv_data, file_name=f"단타추천_{datetime.today().strftime('%Y%m%d')}.csv")

# ==============================================================================
# [탭 2] 가치·배당주 + AI 상승확률 통합 분석 (속도 최적화 버전)
# ==============================================================================
with tab2:
    st.markdown("**배당 3% 이상 · 저PER · 저PBR · 재무안정 · 수급** 합격 종목을 추린 뒤 AI 상승 확률을 계산합니다.")
    col_a, col_b = st.columns(2)
    with col_a:
        min_div = st.slider("최소 배당수익률 (%)", min_value=2.0, max_value=7.0, value=3.0, step=0.5)
    with col_b:
        scan_scope = st.slider("스캔 종목 범위 (시총 상위)", min_value=100, max_value=600, value=300, step=100)

    if st.button("🔍 우량 배당주 + AI 통합 분석 시작", type="primary", key="btn_value"):
        progress_bar2 = st.progress(0)
        status_text2 = st.empty()

        candidates_v = []
        pages_needed = max(1, (scan_scope // 2) // 100)
        step_count = 0
        total_steps = pages_needed * 2

        for m_code, m_name in [("KOSPI", "코스피"), ("KOSDAQ", "코스닥")]:
            for page in range(1, pages_needed + 1):
                step_count += 1
                progress_bar2.progress(int(step_count / total_steps * 20))
                status_text2.text(f"1/3단계: {m_name} 시가총액 상위 종목 목록 불러오는 중... ({step_count}/{total_steps})")
                url = f"https://m.stock.naver.com/api/stocks/marketValue/{m_code}?page={page}&pageSize=100"
                try:
                    res = requests.get(url, headers=HEADERS, timeout=5)
                    if res.status_code != 200:
                        continue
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

        if not candidates_v:
            status_text2.empty()
            progress_bar2.empty()
            st.error("네이버 증권 서버에서 종목 목록을 가져오지 못했습니다. 잠시 후 다시 시도해 주세요.")
        else:
            def check_value_stock(item):
                code = item["종목코드"]
                try:
                    r1 = requests.get(f"https://m.stock.naver.com/api/stock/{code}/integration", headers=HEADERS, timeout=4)
                    if r1.status_code != 200:
                        return None
                    d1 = r1.json()

                    per, est_per, pbr, div_rate, high_52w = None, None, None, 0.0, None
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
                        elif "52주최고" in k:
                            high_52w = v

                    target_per = est_per if (est_per is not None and est_per > 0) else per
                    if div_rate < min_div or div_rate > 15.0:
                        return None
                    if target_per is None or target_per <= 0 or target_per > 15.0:
                        return None
                    if pbr is None or pbr <= 0 or pbr > 1.2:
                        return None

                    trends = d1.get("dealTrendInfos", [])[:5]
                    frgn_5d = sum(int(parse_num(t.get("foreignerPureBuyQuant")) or 0) for t in trends)
                    orgn_5d = sum(int(parse_num(t.get("organPureBuyQuant")) or 0) for t in trends)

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
                    debt_list = metrics.get("부채비율", [])
                    quick_list = metrics.get("당좌비율", [])
                    reserve_list = metrics.get("유보율", [])
                    div_hist = metrics.get("시가배당률", [])

                    score = 0
                    if len(ni_list) >= 3 and all(x > 0 for x in ni_list[-3:]):
                        score += 2
                    elif len(ni_list) >= 1 and ni_list[-1] > 0:
                        score += 1
                    else:
                        return None

                    score += 2 if target_per <= 10.0 else 1
                    if debt_list and debt_list[-1] <= 100.0:
                        score += 1
                    if quick_list and quick_list[-1] >= 100.0:
                        score += 1
                    if reserve_list and reserve_list[-1] >= 500.0:
                        score += 1
                    if len(div_hist) >= 3 and all(x > 0 for x in div_hist[-3:]):
                        score += 1
                    if pbr < 1.0:
                        score += 1

                    drop_high = round((item["현재가"] / high_52w - 1) * 100, 1) if (high_52w and high_52w > 0) else 0
                    if drop_high <= -15.0:
                        score += 1

                    supply = "매도우위"
                    if frgn_5d > 0 and orgn_5d > 0:
                        score += 1
                        supply = "쌍끌이순매수"
                    elif frgn_5d > 0 or orgn_5d > 0:
                        score += 1
                        supply = "외인순매수" if frgn_5d > 0 else "기관순매수"

                    return {
                        "가치점수": score, "시장": item["시장"], "종목코드": code,
                        "종목명": item["종목명"], "현재가": item["현재가"],
                        "배당률(%)": round(div_rate, 2), "PER": round(target_per, 2),
                        "PBR": round(pbr, 2), "5일수급": supply
                    }
                except Exception:
                    return None

            fund_list = []
            total_v = len(candidates_v)
            done_v = 0
            with ThreadPoolExecutor(max_workers=20) as executor:
                futures = [executor.submit(check_value_stock, it) for it in candidates_v]
                for f in as_completed(futures):
                    done_v += 1
                    if done_v % 20 == 0 or done_v == total_v:
                        progress_bar2.progress(20 + int(done_v / total_v * 60))
                        status_text2.text(f"2/3단계: 재무·배당 정밀 채점 중... ({done_v}/{total_v})")
                    r = f.result()
                    if r:
                        fund_list.append(r)

            if not fund_list:
                status_text2.empty()
                progress_bar2.empty()
                st.warning("조건을 충족하는 우량 배당주가 없습니다. 배당률 기준을 조금 낮춰보세요.")
            else:
                top_v = pd.DataFrame(fund_list).sort_values(by=["가치점수", "배당률(%)"], ascending=[False, False]).head(10)
                status_text2.text("3/3단계: 상위 10개 종목 AI 상승 확률 계산 중...")

                probs = []
                for idx_row, (_, r) in enumerate(top_v.iterrows(), 1):
                    progress_bar2.progress(80 + int(idx_row / len(top_v) * 20))
                    suffix = ".KS" if r["시장"] == "코스피" else ".KQ"
                    try:
                        df_p = yf.download(f"{r['종목코드']}{suffix}", start="2020-01-01", progress=False)
                        if isinstance(df_p.columns, pd.MultiIndex):
                            df_p.columns = df_p.columns.get_level_values(0)
                        df_p["Ret1"] = df_p["Close"].pct_change(1)
                        df_p["Ret5"] = df_p["Close"].pct_change(5)
                        df_p["Disp20"] = df_p["Close"] / df_p["Close"].rolling(20).mean() - 1
                        df_p["Target"] = (df_p["Close"].shift(-1) > df_p["Close"]).astype(int)
                        clean_p = df_p.dropna().iloc[:-1]
                        m = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=3, random_state=42, verbose=-1)
                        m.fit(clean_p[["Ret1", "Ret5", "Disp20"]], clean_p["Target"])
                        p_val = m.predict_proba(df_p[["Ret1", "Ret5", "Disp20"]].dropna().iloc[[-1]])[0][1] * 100
                        probs.append(round(p_val, 1))
                    except Exception:
                        probs.append(0.0)

                top_v["AI상승확률(%)"] = probs
                top_v = top_v.sort_values(by=["AI상승확률(%)", "가치점수"], ascending=[False, False])
                top_v["현재가"] = top_v["현재가"].apply(lambda x: f"{x:,}원")

                status_text2.empty()
                progress_bar2.empty()
                st.success("가치·배당주 × AI 상승 확률 통합 분석 완료!")
                st.dataframe(top_v, use_container_width=True, hide_index=True)

                csv_v = top_v.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                st.download_button("📥 엑셀(CSV) 파일로 저장", data=csv_v, file_name=f"가치배당_AI통합_{datetime.today().strftime('%Y%m%d')}.csv")
