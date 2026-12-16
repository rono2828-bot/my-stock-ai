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
    page_title="메르·샌드타이거 Top-Down AI",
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

# ==============================================================================
# [1단계: 메르 Top-Down] 구조적 병목 · 정책 수혜 섹터별 핵심 대장주 맵
# ==============================================================================
MERR_SECTORS = {
    "⚡ 전력기기 (초고압 변압기·전력망 병목)": [
        ("코스피", "267260", "HD현대일렉트릭"), ("코스피", "298040", "효성중공업"),
        ("코스피", "010120", "LS ELECTRIC"), ("코스피", "006260", "LS"),
        ("코스피", "001440", "대한전선"), ("코스피", "103590", "일진전기")
    ],
    "🛡️ 방산·조선 (수주잔고·납기 병목)": [
        ("코스피", "012450", "한화에어로스페이스"), ("코스피", "079550", "LIG넥스원"),
        ("코스피", "064350", "현대로템"), ("코스피", "047810", "한국항공우주"),
        ("코스피", "329180", "HD현대중공업"), ("코스피", "042660", "한화오션"),
        ("코스피", "010140", "삼성중공업"), ("코스피", "009540", "HD한국조선해양")
    ],
    "🏦 금융·지주 밸류업 (자사주 소각·주주환원)": [
        ("코스피", "105560", "KB금융"), ("코스피", "055550", "신한지주"),
        ("코스피", "086790", "하나금융지주"), ("코스피", "316140", "우리금융지주"),
        ("코스피", "138040", "메리츠금융지주"), ("코스피", "005830", "DB손해보험"),
        ("코스피", "000810", "삼성화재"), ("코스피", "028260", "삼성물산"),
        ("코스피", "003550", "LG"), ("코스피", "034730", "SK")
    ],
    "💄 K-뷰티·식품 수출 (글로벌 점유율 확장)": [
        ("코스피", "003230", "삼양식품"), ("코스피", "278470", "에이피알"),
        ("코스피", "192820", "코스맥스"), ("코스피", "161890", "한국콜마"),
        ("코스피", "097950", "CJ제일제당"), ("코스피", "271560", "오리온"),
        ("코스닥", "214150", "클래시스"), ("코스닥", "214450", "파마리서치")
    ],
    "⚛️ 원전·에너지·비철금속 (자원·전력 안보)": [
        ("코스피", "034020", "두산에너빌리티"), ("코스피", "052690", "한전기술"),
        ("코스피", "051600", "한전KPS"), ("코스피", "010130", "고려아연"),
        ("코스피", "103140", "풍산"), ("코스피", "015760", "한국전력")
    ],
    "💾 반도체 소부장·HBM (후공정·패키징 병목)": [
        ("코스피", "000660", "SK하이닉스"), ("코스피", "005930", "삼성전자"),
        ("코스피", "042700", "한미반도체"), ("코스피", "009150", "삼성전기"),
        ("코스닥", "058470", "리노공업"), ("코스닥", "403870", "HPSP"),
        ("코스닥", "039030", "이오테크닉스"), ("코스닥", "240810", "원익IPS")
    ]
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

st.title("📈 메르 Top-Down × 샌드타이거 AI")
st.caption(f"기준일: {datetime.today().strftime('%Y-%m-%d')} | 병목섹터(1단계) → 재무·수급(2단계) → OPM·외인지분·배당성향(3단계)")

with st.expander("💰 내 투자원금 및 켈리 공식(손익비) 설정", expanded=True):
    c_cap1, c_cap2, c_cap3 = st.columns(3)
    with c_cap1:
        total_cash = st.number_input("총 투자 원금 (원)", min_value=1000000, max_value=1000000000, value=10000000, step=1000000)
    with c_cap2:
        kelly_mode = st.selectbox("켈리 비중 강도", ["하프 켈리 (0.5배 · 권장)", "쿼터 켈리 (0.25배 · 보수적)", "풀 켈리 (1.0배 · 공격적)"], index=0)
    with c_cap3:
        crash_guard = st.checkbox("하락장 매수 자동 잠금 (VIX≥25 방어)", value=True)

    k_frac = 0.5 if "하프" in kelly_mode else (0.25 if "쿼터" in kelly_mode else 1.0)

tab1, tab2, tab3 = st.tabs(["💎 메르 3단계 × 샌드타이거", "⚡ 단타 슈팅 × 켈리 AI", "🛡️ 승률법칙 백테스트"])

# ==============================================================================
# [탭 1] 메르 3단계 프레임워크 (Top-Down 섹터 + Bottom-Up 재무 + 3대 메르 지표)
# ==============================================================================
with tab1:
    st.markdown("#### 1단계: 메르의 눈 (Top-Down 구조적 병목·정책 수혜 섹터 선택)")
    scan_mode = st.radio(
        "분석 범위 선택",
        ["🎯 병목 섹터 대장주 집중 분석 (권장)", "🌐 전체 시장 시총 상위 스캔"],
        horizontal=True
    )

    selected_sectors = []
    scan_scope = 200
    if "병목 섹터" in scan_mode:
        selected_sectors = st.multiselect(
            "향후 1~2년간 수주잔고·단가(P) 상승이 예상되는 병목 섹터를 선택하세요:",
            list(MERR_SECTORS.keys()),
            default=list(MERR_SECTORS.keys())[:4]
        )
    else:
        scan_scope = st.slider("전체 시장 스캔 범위 (시총 상위)", min_value=100, max_value=500, value=200, step=100)

    col_f1, col_f2 = st.columns(2)
    with col_f1:
        max_per_cut = st.slider("최대 허용 PER (성장 병목주는 20~25배까지 허용)", min_value=10.0, max_value=35.0, value=22.0, step=1.0)
    with col_f2:
        min_div_cut = st.slider("최소 배당수익률 (% · 성장주 포함 시 1% 권장)", min_value=0.0, max_value=5.0, value=1.0, step=0.5)

    if st.button("🔍 메르 3단계 × 샌드타이거 정밀 분석 시작", type="primary", key="btn_merr"):
        if "병목 섹터" in scan_mode and not selected_sectors:
            st.warning("최소 1개 이상의 병목 섹터를 선택해 주세요.")
        else:
            p_bar = st.progress(0)
            status = st.empty()

            status.text("1/3단계: 글로벌·국내 시황(코스피·VIX·환율) 분석 중...")
            macro_df = load_macro_data()
            latest_m = macro_df.iloc[-1]

            kospi_ok = latest_m["KOSPI_Above_MA60"] == 1
            vix_now = float(latest_m["VIX_Level"])
            usdkrw_now = float(latest_m["USDKRW_Price"])
            is_danger_market = (not kospi_ok) and (vix_now >= 25.0)

            if is_danger_market:
                regime = "🔴 약세·공포장"
                tp_v, sl_v = 0.08, 0.04
            elif not kospi_ok or vix_now >= 20.0:
                regime = "🟡 혼조·조정장"
                tp_v, sl_v = 0.10, 0.05
            else:
                regime = "🟢 강세·안정장"
                tp_v, sl_v = 0.12, 0.05

            m1, m2, m3, m4 = st.columns(4)
            m1.metric("시황 국면", regime)
            m2.metric("코스피 60일선", "상회(양호)" if kospi_ok else "하회(주의)")
            m3.metric("VIX 지수", f"{vix_now:.1f}")
            m4.metric("원/달러 환율", f"{usdkrw_now:,.1f}원")

            if crash_guard and is_danger_market:
                st.error("🚨 [하락장 방어막 발동] 공포장 구간이므로 켈리 공식 신규 매수 비중이 0%로 잠금 처리됩니다.")

            # 분석 대상 종목 리스트 구성
            candidates_v = []
            if "병목 섹터" in scan_mode:
                seen_codes = set()
                for sec in selected_sectors:
                    sec_short = sec.split("(")[0].strip()
                    for m_name, code, name in MERR_SECTORS[sec]:
                        if code not in seen_codes:
                            seen_codes.add(code)
                            candidates_v.append({
                                "섹터": sec_short, "시장": m_name,
                                "종목코드": code, "종목명": name
                            })
            else:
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
                                            "섹터": "시총상위", "시장": m_name,
                                            "종목코드": code, "종목명": s.get("stockName", "")
                                        })
                        except Exception:
                            continue

            # 2단계 & 3단계: 재무·수급 + 메르 3대 핵심 지표(OPM·외인지분변화·배당성향) 정밀 채점
            def evaluate_merr_3step(item):
                code = item["종목코드"]
                try:
                    r1 = requests.get(f"https://m.stock.naver.com/api/stock/{code}/integration", headers=HEADERS, timeout=4)
                    if r1.status_code != 200:
                        return None
                    d1 = r1.json()

                    # 현재가 파싱
                    cur_price = 0
                    for price_key in ["closePrice", "nowPrice"]:
                        if d1.get(price_key):
                            cur_price = int(parse_num(d1.get(price_key)) or 0)
                            break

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
                        elif k in ["현재가", "전일가"] and cur_price == 0 and v:
                            cur_price = int(v)

                    target_per = est_per if (est_per is not None and est_per > 0) else per
                    if div_rate < min_div_cut:
                        return None
                    if target_per is None or target_per <= 0 or target_per > max_per_cut:
                        return None

                    # [메르 지표 ②] 외국인 지분율 변화 & 외인·기관 연속 순매수 추적
                    trends = d1.get("dealTrendInfos", [])[:5]
                    frgn_5d = sum(int(parse_num(t.get("foreignerPureBuyQuant")) or 0) for t in trends)
                    orgn_5d = sum(int(parse_num(t.get("organPureBuyQuant")) or 0) for t in trends)

                    # 외국인 지분율(외국인소진율) 5일 변화 계산
                    frgn_hold_now = parse_num(trends[0].get("foreignerHoldRatio")) if len(trends) >= 1 else None
                    frgn_hold_5d_ago = parse_num(trends[-1].get("foreignerHoldRatio")) if len(trends) >= 2 else None
                    frgn_ratio_diff = round(frgn_hold_now - frgn_hold_5d_ago, 2) if (frgn_hold_now is not None and frgn_hold_5d_ago is not None) else 0.0

                    # 연속 순매수 일수 카운트
                    consec_buy_days = 0
                    for t in trends:
                        fb = int(parse_num(t.get("foreignerPureBuyQuant")) or 0)
                        ob = int(parse_num(t.get("organPureBuyQuant")) or 0)
                        if fb > 0 or ob > 0:
                            consec_buy_days += 1
                        else:
                            break

                    # 연간 재무제표 파싱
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
                    quick_list = metrics.get("당좌비율", [])
                    reserve_list = metrics.get("유보율", [])
                    payout_list = metrics.get("배당성향", [])

                    # 적자 기업 제외
                    if not ni_list or ni_list[-1] <= 0:
                        return None

                    score = 0
                    tags = []

                    # [2단계: 샌드타이거 재무·밸류 기본 점수 (최대 6점)]
                    if len(ni_list) >= 3 and all(x > 0 for x in ni_list[-3:]):
                        score += 2
                        tags.append("3년흑자")
                    else:
                        score += 1

                    if target_per <= 12.0:
                        score += 1
                        tags.append("저PER")
                    if pbr is not None and pbr <= 1.2:
                        score += 1
                        tags.append("저PBR")
                    if debt_list and debt_list[-1] <= 120.0:
                        score += 1
                        tags.append("재무안정")
                    if (quick_list and quick_list[-1] >= 100.0) or (reserve_list and reserve_list[-1] >= 500.0):
                        score += 1

                    # [3단계 메르 지표 ①: 영업이익률(OPM) 추이 — 가격 결정력 검증 (최대 2점)]
                    latest_opm = round(opm_list[-1], 1) if opm_list else 0.0
                    opm_trend_str = f"{latest_opm}%"
                    if len(opm_list) >= 2:
                        opm_diff = round(opm_list[-1] - opm_list[-2], 1)
                        opm_trend_str = f"{latest_opm}%({opm_diff:+.1f}%p)"
                        if opm_list[-1] >= opm_list[-2] and opm_list[-1] >= 10.0:
                            score += 2
                            tags.append("가격결정력(OPM↑)")
                        elif opm_list[-1] >= opm_list[-2]:
                            score += 1
                            tags.append("마진방어")

                    # [3단계 메르 지표 ②: 외국인 지분율 변화 & 스마트머니 연속 수급 (최대 4점)]
                    if frgn_ratio_diff >= 0.05:
                        score += 2
                        tags.append(f"외인지분확대({frgn_ratio_diff:+.2f}%p)")
                    elif frgn_ratio_diff > 0:
                        score += 1

                    supply = "매도우위"
                    if frgn_5d > 0 and orgn_5d > 0:
                        score += 2
                        supply = f"쌍끌이({consec_buy_days}일연속)"
                        tags.append("스마트머니쌍끌이")
                    elif frgn_5d > 0 or orgn_5d > 0:
                        score += 1
                        supply = "외인순매수" if frgn_5d > 0 else "기관순매수"

                    # [3단계 메르 지표 ③: 배당성향 및 주주환원 의지 (최대 2점)]
                    latest_payout = round(payout_list[-1], 1) if payout_list else 0.0
                    if latest_payout >= 25.0 or div_rate >= 3.5:
                        score += 2
                        tags.append("주주환원우수")
                    elif latest_payout >= 15.0 or div_rate >= 2.0:
                        score += 1

                    return {
                        "메르점수(14점)": score,
                        "섹터": item["섹터"],
                        "시장": item["시장"],
                        "종목코드": code,
                        "종목명": item["종목명"],
                        "현재가_숫자": cur_price,
                        "OPM추이": opm_trend_str,
                        "외인지분변화": f"{frgn_ratio_diff:+.2f}%p",
                        "배당성향(%)": latest_payout,
                        "배당률(%)": round(div_rate, 2),
                        "PER": round(target_per, 2),
                        "5일수급": supply,
                        "핵심강점": " ".join(tags)
                    }
                except Exception:
                    return None

            fund_list = []
            total_v = max(len(candidates_v), 1)
            done_v = 0
            with ThreadPoolExecutor(max_workers=15) as executor:
                futures = [executor.submit(evaluate_merr_3step, it) for it in candidates_v]
                for f in as_completed(futures):
                    done_v += 1
                    p_bar.progress(20 + int(done_v / total_v * 55))
                    status.text(f"2/3단계: OPM·외인지분변화·배당성향 정밀 채점 중... ({done_v}/{total_v})")
                    r = f.result()
                    if r:
                        fund_list.append(r)

            if not fund_list:
                status.empty()
                p_bar.empty()
                st.warning("조건을 통과한 종목이 없습니다. 최대 허용 PER을 높이거나 최소 배당률을 낮춰보세요.")
            else:
                top_v = pd.DataFrame(fund_list).sort_values(by=["메르점수(14점)", "배당성향(%)"], ascending=[False, False]).head(12)
                status.text("3/3단계: AI 5일 반등 확률 및 하프 켈리 매수 금액 계산 중...")

                macro_cols = ["KOSPI_Ret_5d", "KOSPI_Above_MA60", "VIX_Level", "USDKRW_Ret_5d"]
                stock_cols = ["Ret1", "Ret5", "Disp20", "Vol_Ratio"]
                all_features = stock_cols + macro_cols

                probs, k_ratios, k_amounts, tp_prices, sl_prices = [], [], [], [], []
                for idx_r, (_, r) in enumerate(top_v.iterrows(), 1):
                    p_bar.progress(75 + int(idx_r / len(top_v) * 25))
                    suffix = ".KS" if r["시장"] == "코스피" else ".KQ"
                    p_val = 0.0
                    cur_p_val = r["현재가_숫자"]
                    try:
                        df_p = yf.download(f"{r['종목코드']}{suffix}", start="2021-01-01", progress=False)
                        if isinstance(df_p.columns, pd.MultiIndex):
                            df_p.columns = df_p.columns.get_level_values(0)
                        if cur_p_val == 0 and len(df_p) > 0:
                            cur_p_val = int(df_p["Close"].iloc[-1])

                        df_p["Ret1"] = df_p["Close"].pct_change(1)
                        df_p["Ret5"] = df_p["Close"].pct_change(5)
                        df_p["Disp20"] = df_p["Close"] / df_p["Close"].rolling(20).mean() - 1
                        df_p["Vol_Ratio"] = df_p["Volume"] / df_p["Volume"].rolling(20).mean()
                        df_p = df_p.join(macro_df[macro_cols]).ffill()
                        df_p["Target"] = ((df_p["High"].rolling(5).max().shift(-5) / df_p["Close"] - 1) >= 0.02).astype(int)
                        clean_p = df_p.dropna(subset=all_features + ["Target"]).iloc[:-5]

                        m = lgb.LGBMClassifier(n_estimators=100, learning_rate=0.03, max_depth=3, random_state=42, verbose=-1)
                        m.fit(clean_p[all_features], clean_p["Target"])
                        p_val = round(m.predict_proba(df_p[all_features].dropna().iloc[[-1]])[0][1] * 100, 1)
                    except Exception:
                        p_val = 0.0

                    probs.append(p_val)
                    if crash_guard and is_danger_market:
                        ratio, amt = 0.0, 0
                    else:
                        ratio, amt = calc_kelly_allocation(total_cash, p_val, tp_v, sl_v, kelly_fraction=k_frac)
                    k_ratios.append(ratio)
                    k_amounts.append(f"{amt:,}원")
                    tp_prices.append(f"{int(cur_p_val * (1 + tp_v)):,}원")
                    sl_prices.append(f"{int(cur_p_val * (1 - sl_v)):,}원")
                    top_v.loc[_, "현재가_숫자"] = cur_p_val

                top_v["AI반등확률(%)"] = probs
                top_v["켈리비중(%)"] = k_ratios
                top_v["권장매수금"] = k_amounts
                top_v["현재가"] = top_v["현재가_숫자"].apply(lambda x: f"{int(x):,}원")
                top_v["목표익절가"] = tp_prices
                top_v["손절기준가"] = sl_prices
                top_v = top_v.drop(columns=["현재가_숫자"]).sort_values(by=["메르점수(14점)", "AI반등확률(%)"], ascending=[False, False])

                status.empty()
                p_bar.empty()
                st.success(f"[{regime}] 메르 3단계 × 샌드타이거 정밀 분석 완료!")
                st.dataframe(top_v, use_container_width=True, hide_index=True)

                csv_v = top_v.to_csv(index=False, encoding="utf-8-sig").encode("utf-8-sig")
                st.download_button("📥 엑셀(CSV) 저장", data=csv_v, file_name=f"메르3단계_샌드타이거_{datetime.today().strftime('%Y%m%d')}.csv")

# ==============================================================================
# [탭 2] 단타 슈팅 AI + 하프 켈리
# ==============================================================================
with tab2:
    st.markdown("**거래량 · 이평선 · 캔들 · 시황 AI** 예측 승률에 **손익비 2:1(익절 +4% / 손절 -2%) 켈리 공식**을 결합했습니다.")
    c1, c2 = st.columns(2)
    with c1:
        scan_limit = st.slider("스캔 종목 수 (유동성 상위)", min_value=60, max_value=240, value=120, step=30)
    with c2:
        strict_mode = st.selectbox("필터 강도", ["완화 모드 (추천 후보 다수)", "엄격 모드 (강한 급등주만)"], index=0)

    vol_cut = 1.1 if "완화" in strict_mode else 1.5
    body_cut = 0.002 if "완화" in strict_mode else 0.01
    strength_cut = 0.50 if "완화" in strict_mode else 0.70

    if st.button("🚀 단타 슈팅 × 켈리 스캔 시작", type="primary", key="btn_short"):
        progress_bar = st.progress(0)
        status_text = st.empty()

        status_text.text("1/3단계: 코스피·코스닥·VIX 시황 분석 중...")
        macro_df = load_macro_data()
        latest_m = macro_df.iloc[-1]
        is_danger_market = (latest_m["KOSPI_Above_MA60"] == 0) and (float(latest_m["VIX_Level"]) >= 25.0)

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
            "KOSPI_Ret_5d", "KOSPI_Above_MA20", "KOSDAQ_Ret_5d", "KOSDAQ_Above_MA20", "VIX_Level"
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
            st.download_button("📥 엑셀(CSV) 저장", data=csv_data, file_name=f"단타_켈리통합_{datetime.today().strftime('%Y%m%d')}.csv")

# ==============================================================================
# [탭 3] 켈리 공식 + 손익비 + 시황 필터 과거 수익률 백테스팅 시뮬레이터
# ==============================================================================
with tab3:
    st.markdown("**'절대 잃지 않는 승률법칙(켈리 비중 + 손익비 2:1 + 하락장 진입 금지)'**을 실제 과거 주가에 적용해 수익률을 검증합니다.")
    b1, b2, b3 = st.columns(3)
    with b1:
        bt_code = st.text_input("검증할 종목코드 (6자리)", value="267260")
    with b2:
        bt_market = st.selectbox("시장 구분", ["코스피 (.KS)", "코스닥 (.KQ)"], index=0)
    with b3:
        bt_tp = st.slider("목표 익절률 (%)", min_value=2.0, max_value=12.0, value=6.0, step=1.0)
    bt_sl = bt_tp / 2.0
    st.caption(f"적용 손절률: **-{bt_sl:.1f}%** (손익비 **2.0 : 1** 자동 고정)")

    if st.button("📊 2년 과거 수익률 백테스팅 실행", type="primary", key="btn_bt"):
        suffix = ".KS" if "코스피" in bt_market else ".KQ"
        yf_sym = f"{bt_code.strip()}{suffix}"

        with st.spinner(f"{yf_sym} 과거 데이터 학습 및 매매 시뮬레이션 중..."):
            macro_df = load_macro_data()
            df_b = yf.download(yf_sym, period="3y", progress=False)
            if isinstance(df_b.columns, pd.MultiIndex):
                df_b.columns = df_b.columns.get_level_values(0)

            if len(df_b) < 250:
                st.error("종목코드를 다시 확인해 주세요. (상장 1년 미만 또는 잘못된 코드)")
            else:
                df_b["Ret1"] = df_b["Close"].pct_change(1)
                df_b["Ret5"] = df_b["Close"].pct_change(5)
                df_b["Disp20"] = df_b["Close"] / df_b["Close"].rolling(20).mean() - 1
                df_b["Vol_Ratio"] = df_b["Volume"] / df_b["Volume"].rolling(20).mean()
                df_b = df_b.join(macro_df[["KOSPI_Ret_5d", "KOSPI_Above_MA60", "VIX_Level"]]).ffill()

                df_b["Target"] = ((df_b["High"].rolling(5).max().shift(-5) / df_b["Close"] - 1) >= (bt_tp / 100.0)).astype(int)
                feats_b = ["Ret1", "Ret5", "Disp20", "Vol_Ratio", "KOSPI_Ret_5d", "KOSPI_Above_MA60", "VIX_Level"]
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
                    is_bad_mkt = (row["KOSPI_Above_MA60"] == 0) and (row["VIX_Level"] >= 25.0)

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
