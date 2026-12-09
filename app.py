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

st.title("📈 시황 연동 주식 AI 발굴기")
st.caption(f"기준일: {datetime.today().strftime('%Y-%m-%d')} | 샌드타이거 가치투자 × 단타 AI")

tab1, tab2 = st.tabs(["💎 샌드타이거 × 시황 AI", "⚡ 단타 슈팅 AI"])

# ==============================================================================
# [탭 1] 샌드타이거 종목발굴 × 거시 시황 연동 AI
# ==============================================================================
with tab1:
    st.markdown("**시황 국면(코스피 추세·VIX·환율)**을 먼저 진단한 뒤, 장세에 맞춰 **샌드타이거 10단계 기준**을 자동 보정합니다.")

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        base_min_div = st.slider("기본 최소 배당률 (%)", min_value=2.0, max_value=6.0, value=3.0, step=0.5)
    with col_s2:
        scan_scope = st.slider("스캔 종목 범위 (시총 상위)", min_value=100, max_value=600, value=300, step=100)

    if st.button("🔍 시황 연동 샌드타이거 발굴 시작", type="primary", key="btn_sandtiger"):
        p_bar = st.progress(0)
        status = st.empty()

        # 1. 시황 데이터 로드 및 현재 국면 판정
        status.text("1/3단계: 글로벌·국내 시황(코스피·VIX·환율) 분석 중...")
        macro_df = load_macro_data()
        latest_m = macro_df.iloc[-1]

        kospi_ok = latest_m["KOSPI_Above_MA60"] == 1
        vix_now = float(latest_m["VIX_Level"])
        usdkrw_now = float(latest_m["USDKRW_Price"])

        if not kospi_ok and vix_now >= 25.0:
            regime = "🔴 약세·공포장"
            eff_min_div = max(base_min_div, 4.0)
            eff_max_pbr = 0.85
            buy_guide = "초저평가 고배당 방어주 위주 · 1차 분할매수 비중 15% 권장"
        elif not kospi_ok or vix_now >= 20.0:
            regime = "🟡 혼조·조정장"
            eff_min_div = max(base_min_div, 3.5)
            eff_max_pbr = 1.0
            buy_guide = "재무안정·수급 유입 우량주 중심 · 1차 분할매수 비중 20% 권장"
        else:
            regime = "🟢 강세·안정장"
            eff_min_div = base_min_div
            eff_max_pbr = 1.2
            buy_guide = "표준 샌드타이거 기준 적용 · 1차 분할매수 비중 30% 권장"

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("현재 시황 국면", regime)
        m2.metric("코스피 60일선", "상회(양호)" if kospi_ok else "하회(주의)")
        m3.metric("VIX 공포지수", f"{vix_now:.1f}")
        m4.metric("원/달러 환율", f"{usdkrw_now:,.1f}원")
        st.info(f"**[시황 자동 보정 적용]** 최소 배당률 **{eff_min_div}%** / PBR **{eff_max_pbr}배 이하** 기준 적용 | {buy_guide}")

        # 2. 종목 목록 수집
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

        # 3. 샌드타이거 재무·수급 채점
        def evaluate_sandtiger(item):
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
                if div_rate < eff_min_div or div_rate > 15.0:
                    return None
                if target_per is None or target_per <= 0 or target_per > 15.0:
                    return None
                if pbr is None or pbr <= 0 or pbr > eff_max_pbr:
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
                tags = []
                if len(ni_list) >= 3 and all(x > 0 for x in ni_list[-3:]):
                    score += 2
                    tags.append("3년흑자")
                elif len(ni_list) >= 1 and ni_list[-1] > 0:
                    score += 1
                else:
                    return None

                if target_per <= 10.0:
                    score += 2
                    tags.append("저PER")
                else:
                    score += 1

                if debt_list and debt_list[-1] <= 100.0:
                    score += 1
                    tags.append("저부채")
                if quick_list and quick_list[-1] >= 100.0:
                    score += 1
                if reserve_list and reserve_list[-1] >= 500.0:
                    score += 1
                if len(div_hist) >= 3 and all(x > 0 for x in div_hist[-3:]):
                    score += 1
                    tags.append("3년배당")
                if pbr < 1.0:
                    score += 1
                    tags.append("저PBR")

                drop_high = round((item["현재가"] / high_52w - 1) * 100, 1) if (high_52w and high_52w > 0) else 0
                if drop_high <= -15.0:
                    score += 1
                    tags.append("눌림목")

                supply = "매도우위"
                if frgn_5d > 0 and orgn_5d > 0:
                    score += 2 if not kospi_ok else 1  # 조정장·약세장에서 쌍끌이 수급 가산점
                    supply = "쌍끌이순매수"
                    tags.append("쌍끌이수급")
                elif frgn_5d > 0 or orgn_5d > 0:
                    score += 1
                    supply = "외인순매수" if frgn_5d > 0 else "기관순매수"

                return {
                    "가치점수": score, "시장": item["시장"], "종목코드": code,
                    "종목명": item["종목명"], "현재가": item["현재가"],
                    "배당률(%)": round(div_rate, 2), "PER": round(target_per, 2),
                    "PBR": round(pbr, 2), "고점대비(%)": drop_high,
                    "5일수급": supply, "핵심강점": " ".join(tags)
                }
            except Exception:
                return None

        fund_list = []
        total_v = max(len(candidates_v), 1)
        done_v = 0
        with ThreadPoolExecutor(max_workers=20) as executor:
            futures = [executor.submit(evaluate_sandtiger, it) for it in candidates_v]
            for f in as_completed(futures):
                done_v += 1
                if done_v % 25 == 0 or done_v == total_v:
                    p_bar.progress(20 + int(done_v / total_v * 55))
                    status.text(f"2/3단계: 샌드타이거 재무·수급 채점 중... ({done_v}/{total_v})")
                r = f.result()
                if r:
                    fund_list.append(r)

        if not fund_list:
            status.empty()
            p_bar.empty()
            st.warning("현재 시황 보정 기준을 통과한 종목이 없습니다. 기본 최소 배당률을 낮춰 다시 시도해 보세요.")
        else:
            top_v = pd.DataFrame(fund_list).sort_values(by=["가치점수", "배당률(%)"], ascending=[False, False]).head(12)
            status.text("3/3단계: 시황 변수 결합 AI(LightGBM) 5일 반등 확률 계산 중...")

            macro_cols = ["KOSPI_Ret_5d", "KOSPI_Above_MA60", "VIX_Level", "USDKRW_Ret_5d"]
            stock_cols = ["Ret1", "Ret5", "Disp20", "Vol_Ratio"]
            all_features = stock_cols + macro_cols

            probs = []
            for idx_r, (_, r) in enumerate(top_v.iterrows(), 1):
                p_bar.progress(75 + int(idx_r / len(top_v) * 25))
                suffix = ".KS" if r["시장"] == "코스피" else ".KQ"
                try:
                    df_p = yf.download(f"{r['종목코드']}{suffix}", start="2021-01-01", progress=False)
                    if isinstance(df_p.columns, pd.MultiIndex):
                        df_p.columns = df_p.columns.get_level_values(0)
                    df_p["Ret1"] = df_p["Close"].pct_change(1)
                    df_p["Ret5"] = df_p["Close"].pct_change(5)
                    df_p["Disp20"] = df_p["Close"] / df_p["Close"].rolling(20).mean() - 1
                    df_p["Vol_Ratio"] = df_p["Volume"] / df_p["Volume"].rolling(20).mean()
                    df_p = df_p.join(macro_df[macro_cols]).ffill()

                    # 향후 5거래일 내 +2% 이상 반등 확률 학습
                    df_p["Target"] = ((df_p["High"].rolling(5).max().shift(-5) / df_p["Close"] - 1) >= 0.02).astype(int)
                    clean_p = df_p.dropna(subset=all_features + ["Target"]).iloc[:-5]

                    m = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=3, random_state=42, verbose=-1)
                    m.fit(clean_p[all_features], clean_p["Target"])
                    latest_x = df_p[all_features].dropna().iloc[[-1]]
                    p_val = m.predict_proba(latest_x)[0][1] * 100
                    probs.append(round(p_val, 1))
                except Exception:
                    probs.append(0.0)

            top_v["시황AI반등확률(%)"] = probs
            top_v = top_v.sort_values(by=["가치점수", "시황AI반등확률(%)"], ascending=[False, False])
            top_v["현재가"] = top_v["현재가"].apply(lambda x: f"{x:,}원")

            status.empty()
            p_bar.empty()
            st.success(f"[{regime}] 시황 반영 샌드타이거 우량 배당주 분석 완료!")
            st.dataframe(top_v, use_container_width=True, hide_index=True)

            csv_v = top_v.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button("📥 엑셀(CSV) 파일로 저장", data=csv_v, file_name=f"시황연동_샌드타이거_{datetime.today().strftime('%Y%m%d')}.csv")

# ==============================================================================
# [탭 2] 단타 슈팅 AI (속도 개선 및 조건 조절 가능 버전)
# ==============================================================================
with tab2:
    st.markdown("**거래량 급증 · 이평선 정배열 · 강한 양봉 · 시황**을 학습해 내일 **+2% 이상 슈팅 확률**을 예측합니다.")
    c1, c2 = st.columns(2)
    with c1:
        scan_limit = st.slider("스캔 종목 수 (유동성 상위)", min_value=60, max_value=240, value=120, step=30)
    with c2:
        strict_mode = st.selectbox("필터 강도", ["완화 모드 (추천 후보 다수)", "엄격 모드 (강한 급등주만)"], index=0)

    vol_cut = 1.1 if "완화" in strict_mode else 1.5
    body_cut = 0.002 if "완화" in strict_mode else 0.01
    strength_cut = 0.50 if "완화" in strict_mode else 0.70

    if st.button("🚀 단타 유망주 스캔 시작", type="primary", key="btn_short"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        status_text.text("1/3단계: 코스피·코스닥·VIX 시황 분석 중...")
        macro_df = load_macro_data()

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

        # 한 번에 일괄 다운로드하여 속도 대폭 향상
        ticker_list = [c["yf_ticker"] for c in candidates]
        bulk_data = yf.download(ticker_list, period="2y", group_by="ticker", progress=False, threads=True)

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
            if idx % 15 == 0 or idx == total:
                status_text.text(f"3/3단계: AI 슈팅 확률 계산 중... ({idx}/{total})")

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
            st.warning("현재 필터 조건에 부합하는 종목이 없습니다.")
        else:
            res_df = pd.DataFrame(results).sort_values(by=["슈팅확률(%)", "거래량배수"], ascending=[False, False])
            st.success(f"총 {len(res_df)}개의 단타 유망 종목을 찾았습니다!")
            st.dataframe(res_df, use_container_width=True, hide_index=True)

            csv_data = res_df.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
            st.download_button("📥 엑셀(CSV) 파일로 저장", data=csv_data, file_name=f"단타추천_{datetime.today().strftime('%Y%m%d')}.csv")
