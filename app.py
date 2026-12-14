"""股票自動分析儀表板（線圖技術分析、消息面、名人選股追蹤、短長期獲利判斷）。"""

from datetime import date
import importlib
import json
import os

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from src.ai_advisor import generate_ai_report
from src.backtest_engine import STRATEGY_OPTIONS, run_backtest
from src.batch_scanner import (
    load_watchlist,
    run_daily_batch_scan,
    save_watchlist,
)
from src.config import DEFAULT_WATCHLIST, FAMOUS_INVESTORS_13F, SCANNER_UNIVERSE
from src.decision import evaluate_profit_potential
from src.event_guard import check_stock_upcoming_events
from src import guides as _guides

_guides = importlib.reload(_guides)
BEGINNER_STOCK_GUIDE = _guides.BEGINNER_STOCK_GUIDE
CHART_READING_GUIDE = _guides.CHART_READING_GUIDE
REBOUND_TRADING_GUIDE = getattr(_guides, "REBOUND_TRADING_GUIDE", "")
SHORT_SELLING_GUIDE = _guides.SHORT_SELLING_GUIDE
from src.guru_tracker import (
    check_guru_matches_for_stock,
    fetch_investor_13f,
    fetch_tw_institutional_flows,
)
from src import tw_realtime as _tw_realtime

_tw_realtime = importlib.reload(_tw_realtime)
fetch_intraday_5m = _tw_realtime.fetch_intraday_5m
fetch_tw_realtime_quotes = _tw_realtime.fetch_tw_realtime_quotes
get_tw_market_status = _tw_realtime.get_tw_market_status

from src import market_data as _market_data

_market_data = importlib.reload(_market_data)
fetch_stock_bundle = _market_data.fetch_stock_bundle
from src.news_analysis import fetch_and_analyze_news
from src.news_sentiment_monitor import (
    evaluate_market_extreme_signal,
    run_daily_premarket_monitor,
)
from src.opportunity_scanner import (
    generate_ai_swap_brief,
    run_opportunity_and_swap_scan,
)
from src import rebound_radar as _rebound_radar

_rebound_radar = importlib.reload(_rebound_radar)
analyze_rebound_setup = _rebound_radar.analyze_rebound_setup
detect_ma60_resistance = _rebound_radar.detect_ma60_resistance
detect_support_and_false_breakdown = _rebound_radar.detect_support_and_false_breakdown
scan_market_and_stocks_rebound = _rebound_radar.scan_market_and_stocks_rebound

from src.technical import analyze_technicals
from src import trade_gate as _trade_gate

_trade_gate = importlib.reload(_trade_gate)
LIGHT_EXPOSURE_LIMITS = _trade_gate.LIGHT_EXPOSURE_LIMITS
evaluate_entry_gate = _trade_gate.evaluate_entry_gate
evaluate_exit_verdict = _trade_gate.evaluate_exit_verdict
evaluate_portfolio_exposure = _trade_gate.evaluate_portfolio_exposure
load_portfolio = _trade_gate.load_portfolio
remove_position = _trade_gate.remove_position
save_portfolio = _trade_gate.save_portfolio
upsert_position = _trade_gate.upsert_position
from src.trade_journal import (
    compute_journal_review,
    delete_trade,
    list_trades,
    log_closed_trade,
)
from src.tw_strategy import (
    calculate_position_sizing,
    evaluate_etf_rebalance,
    evaluate_tw_five_dimensions,
)
from src.twse_data import fetch_twse_margin_summary, fetch_twse_sector_flow


st.set_page_config(
    page_title="智慧股票自動分析系統",
    page_icon="📈",
    layout="wide",
)


def _sync_cloud_secrets() -> None:
    """將 Streamlit Cloud Secrets 同步至 os.environ，供各分析與推播模組讀取。"""
    keys = (
        "GEMINI_API_KEY",
        "SEC_USER_AGENT",
        "WEBHOOK_URL",
        "WEBHOOK_CHANNEL",
        "TELEGRAM_BOT_TOKEN",
        "TELEGRAM_CHAT_ID",
        "APP_PASSWORD",
    )
    try:
        secrets_obj = st.secrets
        for k in keys:
            if k in secrets_obj and not os.environ.get(k):
                os.environ[k] = str(secrets_obj[k])
    except Exception:
        # 本機無 .streamlit/secrets.toml 時安全略過
        pass


def _require_password_if_configured() -> None:
    """若已設定 APP_PASSWORD，於網頁入口顯示密碼鎖保護個人帳本與 API 額度。"""
    expected = os.getenv("APP_PASSWORD", "").strip()
    if not expected:
        return
    if st.session_state.get("authenticated") is True:
        return

    st.title("🔐 智慧股票自動分析系統")
    st.caption("此網頁版已啟用個人存取保護，請輸入系統密碼後繼續。")
    pwd = st.text_input("請輸入系統存取密碼", type="password", key="login_pwd_input")
    if st.button("🔓 登入系統", type="primary", key="btn_login"):
        if pwd == expected:
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("密碼錯誤，請再試一次。")
    st.stop()


_sync_cloud_secrets()
_require_password_if_configured()

st.title("📈 智慧股票自動分析系統")
st.caption("整合線圖技術分析、消息面情緒、名人選股追蹤與短期／長期獲利判斷（支援台股與美股）")


def _build_price_chart(
    df: pd.DataFrame,
    symbol: str,
    sub_indicator: str,
    rebound_sig=None,
) -> go.Figure:
    """建立含 K 線、均線（含 60MA 季線）、支撐/缺口標註與副圖指標的互動式 Plotly 圖表。"""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.7, 0.3],
    )

    fig.add_trace(
        go.Candlestick(
            x=df.index,
            open=df["Open"],
            high=df["High"],
            low=df["Low"],
            close=df["Close"],
            name="K 線",
            increasing_line_color="#ef5350",  # 台股習慣紅漲綠跌
            decreasing_line_color="#26a69a",
        ),
        row=1,
        col=1,
    )

    for col_name, label, color in [
        ("SMA_5", "5日線", "#ffa726"),
        ("SMA_20", "20日線", "#42a5f5"),
        ("SMA_50", "50MA(波段線)", "#ab47bc"),
        ("SMA_60", "60MA(台股季線)", "#ec407a"),
        ("SMA_150", "150MA(半年線)", "#66bb6a"),
        ("SMA_200", "200MA(年線)", "#78909c"),
    ]:
        if col_name not in df.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df[col_name],
                name=label,
                line=dict(width=1.4, color=color),
            ),
            row=1,
            col=1,
        )

    if rebound_sig is not None:
        key_sup = float(getattr(rebound_sig, "key_support_price", 0.0) or 0.0)
        if key_sup > 0:
            sup_src = getattr(rebound_sig, "support_source", "") or "關鍵支撐"
            fig.add_hline(
                y=key_sup,
                line_dash="dash",
                line_color="#26a69a",
                line_width=1.4,
                annotation_text=f"{sup_src} {key_sup:,.2f}",
                annotation_position="bottom right",
                row=1,
                col=1,
            )
        ngap = getattr(rebound_sig, "nearest_gap", None)
        if ngap is not None and not getattr(ngap, "filled", True):
            fig.add_hrect(
                y0=ngap.gap_low,
                y1=ngap.gap_high,
                fillcolor="rgba(255, 167, 38, 0.16)",
                line_width=1,
                line_dash="dot",
                line_color="rgba(255, 167, 38, 0.7)",
                annotation_text=f"未補缺口 {ngap.gap_low:,.2f}~{ngap.gap_high:,.2f}",
                annotation_position="top right",
                row=1,
                col=1,
            )

    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["BB_Upper"],
            name="布林上軌",
            line=dict(width=1, dash="dot", color="rgba(150,150,150,0.6)"),
        ),
        row=1,
        col=1,
    )
    fig.add_trace(
        go.Scatter(
            x=df.index,
            y=df["BB_Lower"],
            name="布林下軌",
            line=dict(width=1, dash="dot", color="rgba(150,150,150,0.6)"),
            fill="tonexty",
            fillcolor="rgba(150,150,150,0.08)",
        ),
        row=1,
        col=1,
    )

    if sub_indicator == "成交量":
        colors = [
            "#ef5350" if c >= o else "#26a69a"
            for o, c in zip(df["Open"], df["Close"])
        ]
        fig.add_trace(
            go.Bar(x=df.index, y=df["Volume"], name="成交量", marker_color=colors),
            row=2,
            col=1,
        )
    elif sub_indicator == "RSI (14)":
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["RSI_14"],
                name="RSI (14)",
                line=dict(color="#29b6f6", width=1.6),
            ),
            row=2,
            col=1,
        )
        fig.add_hline(y=70, line_dash="dash", line_color="red", row=2, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="green", row=2, col=1)
    else:
        hist_colors = ["#ef5350" if v >= 0 else "#26a69a" for v in df["MACD_Hist"]]
        fig.add_trace(
            go.Bar(x=df.index, y=df["MACD_Hist"], name="MACD 柱狀", marker_color=hist_colors),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["MACD"], name="MACD", line=dict(color="#ffa726", width=1.4)),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(x=df.index, y=df["MACD_Signal"], name="訊號線", line=dict(color="#42a5f5", width=1.4)),
            row=2,
            col=1,
        )

    fig.update_layout(
        title=f"{symbol} 線圖與技術指標",
        xaxis_rangeslider_visible=False,
        height=620,
        margin=dict(l=20, r=20, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# --- 側邊欄設定 ---
with st.sidebar:
    st.header("🔍 分析設定")
    if "selected_symbol" not in st.session_state:
        st.session_state["selected_symbol"] = "2330.TW"

    symbol_input = st.text_input(
        "輸入股票或指數代碼（支援中文如「大盤」、「台指」）",
        value=st.session_state["selected_symbol"],
        help="例如：大盤、台指、^TWII、2330、2330.TW、0050.TW、NVDA、AAPL",
    )

    st.write("快速切換範例股：")
    for group_name, symbols in DEFAULT_WATCHLIST.items():
        st.caption(group_name)
        cols = st.columns(len(symbols))
        for idx, sym in enumerate(symbols):
            if cols[idx].button(sym, use_container_width=True, key=f"btn_{sym}"):
                st.session_state["selected_symbol"] = sym
                st.rerun()

    period_label = st.selectbox(
        "線圖觀察週期",
        options=["3 個月", "6 個月", "1 年", "2 年"],
        index=2,
    )
    period_map = {"3 個月": "3mo", "6 個月": "6mo", "1 年": "1y", "2 年": "2y"}
    selected_period = period_map[period_label]

    sub_indicator = st.radio(
        "副圖指標",
        options=["成交量", "RSI (14)", "MACD"],
        horizontal=True,
    )

    st.divider()
    st.subheader("🎯 台股操盤模式與風控")
    tw_mode = st.radio(
        "台股分析模式",
        options=["存股模式", "短線模式"],
        index=0,
        horizontal=True,
        help="存股模式聚焦長均線與基本面；短線模式聚焦頸線突破、籌碼與 2:1 盈虧比。",
    )
    total_capital = st.number_input(
        "部位試算總資金 (NTD)",
        min_value=100_000,
        max_value=100_000_000,
        value=1_000_000,
        step=100_000,
    )
    risk_pct = st.slider(
        "單筆最大風險限制 (%)",
        min_value=0.5,
        max_value=3.0,
        value=1.5,
        step=0.25,
    )

    st.divider()
    st.subheader("⏱️ 台股盤中即時看盤設定")
    auto_live_refresh = st.toggle(
        "啟用盤中自動即時更新",
        value=True,
        key="tw_auto_live_toggle",
        help="台股交易時段 (09:00~13:30) 自動定時抓取 TWSE MIS 即時報價，休市時自動暫停。",
    )
    refresh_sec_val = st.segmented_control(
        "自動更新頻率",
        options=[10, 15, 30, 60],
        default=15,
        format_func=lambda s: f"{s} 秒",
        key="tw_refresh_sec",
    )
    refresh_sec = int(refresh_sec_val) if refresh_sec_val else 15
    if st.button("🔄 立即強制刷新最新報價", width="stretch", key="btn_force_refresh_quote"):
        st.session_state["force_refresh_once"] = True
        st.rerun()

    st.divider()
    st.subheader("🤖 Gemini AI 設定（選填）")
    gemini_key = st.text_input(
        "Gemini API Key",
        type="password",
        help="留空仍可使用純量化規則與關鍵字分析；填入後可啟用 AI 綜合研究報告。",
    )

    run_btn = st.button("🚀 開始自動分析", type="primary", width="stretch")
    st.divider()
    st.caption(
        "⚠️ 免責聲明：本系統僅供程式化資料整理與研究參考，不構成任何投資買賣建議，投資前請審慎評估自身風險。"
    )


# --- 主分析流程 ---
target_symbol = symbol_input.strip()
if not target_symbol:
    st.info("請於左側輸入股票代碼後點擊「開始自動分析」。")
    st.stop()

if run_btn or "last_analyzed" not in st.session_state or st.session_state["last_analyzed"] != (target_symbol, selected_period):
    st.session_state["last_analyzed"] = (target_symbol, selected_period)

force_refresh_now = bool(st.session_state.pop("force_refresh_once", False)) or bool(run_btn)
with st.spinner(f"正在擷取 {target_symbol} 行情、新聞與籌碼資料..."):
    bundle = fetch_stock_bundle(
        target_symbol,
        period=selected_period,
        force_refresh=force_refresh_now,
    )

if bundle is None:
    st.error(f"找不到 `{target_symbol}` 的行情資料，請確認代碼是否正確（例如大盤可輸入 `大盤`、`台指`、`^TWII`，台股如 `2330` 或 `2330.TW`，美股如 `NVDA`）。")
    st.stop()

tech_res = analyze_technicals(bundle.history)
news_res = fetch_and_analyze_news(bundle.symbol, bundle.info.get("name", bundle.symbol), bundle.market)

# 名人選股 / 法人籌碼加分計算
smart_bonus = 0.0
guru_notes = ""
guru_matches = []
tw_flows = None

if bundle.market == "US":
    if bundle.symbol.startswith("^"):
        guru_notes = "大盤指數無單一公司 13F 交叉比對"
    else:
        guru_matches = check_guru_matches_for_stock(bundle.info.get("name", ""), bundle.symbol)
        if guru_matches:
            smart_bonus = min(20.0, 10.0 * len(guru_matches))
            names = "、".join(m["機構名稱"].split(" (")[0] for m in guru_matches)
            guru_notes = f"追蹤清單中有 {len(guru_matches)} 家知名機構最新 13F 持有此標的（{names}）"
        else:
            guru_notes = "追蹤之 13F 名人機構前 25 大持倉目前未見此標的"
else:
    tw_flows = fetch_tw_institutional_flows(bundle.symbol, days=20)
    if tw_flows and not tw_flows.get("error"):
        s = tw_flows["summary"]
        if tw_flows.get("is_market_total"):
            total_net = round(s.get("外資合計", 0.0) + s.get("投信合計", 0.0), 2)
            if total_net > 0:
                smart_bonus = 12.0
                guru_notes = f"近 20 日大盤外資與投信合計買超 {total_net:,.2f} 億元"
            elif total_net < 0:
                smart_bonus = -10.0
                guru_notes = f"近 20 日大盤外資與投信合計賣超 {abs(total_net):,.2f} 億元"
            else:
                guru_notes = "近 20 日大盤三大法人買賣超大致持平"
        else:
            total_net = s.get("外資合計(張)", 0) + s.get("投信合計(張)", 0)
            if total_net > 0:
                smart_bonus = 12.0
                guru_notes = f"近 20 日外資與投信合計買超 {total_net:,} 張"
            elif total_net < 0:
                smart_bonus = -10.0
                guru_notes = f"近 20 日外資與投信合計賣超 {abs(total_net):,} 張"
            else:
                guru_notes = "近 20 日三大法人買賣超大致持平"

assessment = evaluate_profit_potential(
    tech=tech_res,
    news=news_res,
    info=bundle.info,
    smart_money_bonus=smart_bonus,
    smart_money_note=guru_notes,
)

tw_quant = None
if bundle.market == "TW":
    tw_quant = evaluate_tw_five_dimensions(
        tech=tech_res,
        tw_flows=tw_flows,
        info=bundle.info,
        mode=tw_mode,
        total_capital=float(total_capital),
        risk_pct=float(risk_pct),
    )

# --- 頂部台股盤中即時看盤看板 (@st.fragment 自動局部刷新) ---
tw_now_status = get_tw_market_status()
fragment_run_every = (
    refresh_sec
    if (auto_live_refresh and (tw_now_status["is_open"] or tw_now_status["is_premarket"]))
    else None
)


@st.fragment(run_every=fragment_run_every)
def _render_tw_realtime_panel(active_symbol: str, active_market: str) -> None:
    st_now = get_tw_market_status()
    focus_sym = (
        active_symbol.upper()
        if (active_market == "TW" and active_symbol.upper() != "^TWII")
        else "2330.TW"
    )
    watch_syms = ["^TWII", focus_sym]
    quotes = fetch_tw_realtime_quotes(watch_syms)
    idx_q = quotes.get("^TWII")
    focus_q = quotes.get(focus_sym)

    with st.container(border=True):
        top_c1, top_c2 = st.columns([3, 1], vertical_alignment="center")
        with top_c1:
            mode_note = (
                f"每 {refresh_sec} 秒自動更新"
                if (auto_live_refresh and (st_now["is_open"] or st_now["is_premarket"]))
                else ("盤中自動更新已暫停" if (st_now["is_open"] or st_now["is_premarket"]) else "休市期間不自動輪詢")
            )
            src_note = focus_q.source if focus_q else (idx_q.source if idx_q else "暫無資料")
            qtime_note = (focus_q.quote_time if focus_q and focus_q.quote_time else (idx_q.quote_time if idx_q else ""))
            st.markdown(
                f"**{st_now['label']}** ｜ 台北時間 `{st_now['taipei_time']}` ｜ "
                f"來源：`{src_note}`"
                + (f"（成交時間 `{qtime_note}`）" if qtime_note else "")
                + f" ｜ _{mode_note}_"
            )
        with top_c2:
            if st.button(
                "⚡ 同步即時價至全頁分析",
                width="stretch",
                key="btn_sync_live_to_page",
            ):
                st.session_state["force_refresh_once"] = True
                st.rerun(scope="app")

        rm1, rm2, rm3, rm4 = st.columns(4)
        if idx_q is not None:
            rm1.metric(
                "加權指數 (^TWII)",
                f"{idx_q.price:,.2f}",
                f"{idx_q.change:+.2f} ({idx_q.change_pct:+.2f}%)",
            )
        else:
            rm1.metric("加權指數 (^TWII)", "暫無報價", None)

        if focus_q is not None:
            rm2.metric(
                f"{focus_q.name[:10]} ({focus_q.symbol})",
                f"{focus_q.price:,.2f}",
                f"{focus_q.change:+.2f} ({focus_q.change_pct:+.2f}%)",
            )
            rm3.metric(
                "今日開盤 / 區間",
                f"{focus_q.open_price:,.2f}",
                f"高 {focus_q.high_price:,.2f} / 低 {focus_q.low_price:,.2f}",
                delta_color="off",
            )
            rm4.metric(
                "今日累計成交量",
                f"{focus_q.volume_lots:,} 張",
                f"昨收 {focus_q.prev_close:,.2f}",
                delta_color="off",
            )
        else:
            rm2.metric(focus_sym, "暫無報價", None)
            rm3.metric("今日開盤 / 區間", "-", None)
            rm4.metric("今日累計成交量", "-", None)

        if focus_q is not None and (focus_q.best_bids or focus_q.best_asks):
            with st.expander("📊 查看即時五檔委買／委賣與內外盤力道"):
                bid_total = sum(v for _, v in focus_q.best_bids)
                ask_total = sum(v for _, v in focus_q.best_asks)
                ratio_txt = (
                    f"委買五檔合計 `{bid_total:,}` 張 vs 委賣五檔合計 `{ask_total:,}` 張"
                    + (
                        "（🟢 委買掛單較積極）"
                        if bid_total > ask_total * 1.1
                        else ("（🔴 委賣掛單較沉重）" if ask_total > bid_total * 1.1 else "（⚪ 買賣力道均衡）")
                    )
                )
                st.caption(ratio_txt)
                rows_5 = []
                for idx_lv in range(5):
                    bp, bv = focus_q.best_bids[idx_lv] if idx_lv < len(focus_q.best_bids) else (None, None)
                    ap, av = focus_q.best_asks[idx_lv] if idx_lv < len(focus_q.best_asks) else (None, None)
                    rows_5.append(
                        {
                            "檔位": f"第 {idx_lv + 1} 檔",
                            "委買量(張)": f"{bv:,}" if bv is not None else "-",
                            "委買價": f"{bp:,.2f}" if bp is not None else "-",
                            "委賣價": f"{ap:,.2f}" if ap is not None else "-",
                            "委賣量(張)": f"{av:,}" if av is not None else "-",
                        }
                    )
                st.dataframe(pd.DataFrame(rows_5), width="stretch", hide_index=True)


_render_tw_realtime_panel(bundle.symbol, bundle.market)

# --- 頂部摘要指標列 ---
latest_row = tech_res.df.iloc[-1]
prev_row = tech_res.df.iloc[-2] if len(tech_res.df) >= 2 else latest_row
chg = float(latest_row["Close"] - prev_row["Close"])
chg_pct = (chg / float(prev_row["Close"]) * 100) if float(prev_row["Close"]) else 0.0

st.subheader(f"{bundle.info.get('name', bundle.symbol)} (`{bundle.symbol}`)")
if bundle.info.get("live_quote_time"):
    st.caption(
        f"⚡ 已同步盤中最新價格（來源：{bundle.info.get('live_quote_source', '')} ｜ 時間：{bundle.info.get('live_quote_time', '')}）"
    )
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("最新收盤價", f"{tech_res.latest_close:,.2f} {bundle.info.get('currency', '')}", f"{chg:+.2f} ({chg_pct:+.2f}%)")
m2.metric("技術面評分", f"{tech_res.score} / 100")
m3.metric("消息面評分", f"{news_res.overall_score} / 100", news_res.sentiment_label)
if tw_quant is not None:
    m4.metric(f"台股五維度 ({tw_quant.mode})", f"{tw_quant.total_score:+.1f} / 10", tw_quant.score_label)
    m5.metric("溫斯坦階段", tech_res.weinstein_stage.split("（")[0])
else:
    m4.metric("短期獲利評分", f"{assessment.short_term_score} / 100")
    m5.metric("長期獲利評分", f"{assessment.long_term_score} / 100")

# --- 分頁內容 ---
tab1, tab_opp, tab_rebound, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab_guide = st.tabs(
    [
        "📊 綜合獲利判斷",
        "🎯 1~4週多空選股與換股",
        "⚡ 反攻與搶反彈",
        "📈 線圖與技術分析",
        "📰 消息面與情緒",
        "🏆 名人選股與籌碼追蹤",
        "🚨 盤前風險預警",
        "🧪 策略回測與勝率驗證",
        "💼 持股帳本與進退場裁判",
        "⏰ 批次掃描與推播",
        "📒 交易日誌與復盤",
        "🎓 新手看盤與做空教學",
    ]
)

with tab1:
    pm_state = st.session_state.get("premarket_report")
    active_light = pm_state.risk_light if pm_state is not None else "綠燈"
    portfolio_data = load_portfolio()
    port_positions = portfolio_data.get("positions", [])
    port_capital = float(portfolio_data.get("total_capital") or total_capital)
    # 估算目前水位（若為當前查詢標的用最新收盤價，其餘用均價暫估）
    quick_prices = {str(p.get("symbol", "")).upper(): float(p.get("avg_cost", 0.0)) for p in port_positions}
    quick_prices[bundle.symbol.upper()] = tech_res.latest_close
    quick_exposure = evaluate_portfolio_exposure(port_positions, quick_prices, port_capital, active_light)

    pos_plan_for_gate = (
        tw_quant.position_plan
        if tw_quant is not None
        else calculate_position_sizing(tech_res, total_capital=port_capital, risk_pct=float(risk_pct))
    )
    stock_event_info = check_stock_upcoming_events(bundle.symbol, days_ahead=3)
    gate_verdict = evaluate_entry_gate(
        risk_light=active_light,
        current_exposure_pct=quick_exposure["exposure_pct"],
        total_capital=port_capital,
        entry_price=tech_res.latest_close,
        suggested_shares=pos_plan_for_gate.suggested_shares,
        weinstein_stage=tech_res.weinstein_stage,
        meets_rr_rule=pos_plan_for_gate.meets_rr_rule,
        risk_reward_ratio=pos_plan_for_gate.risk_reward_ratio,
        etf_status=(tw_quant.etf_status if tw_quant is not None else ""),
        upcoming_stock_events=stock_event_info["events"],
    )

    st.markdown("### 🚦 統一進場裁判閘門（Master Trade Gate）")
    if pm_state is None:
        st.caption("⚠️ 尚未執行盤前掃描，目前暫以「綠燈」試算；建議先至『🚨 盤前風險預警』取得今日真實大盤風險燈號。")
    if gate_verdict.allowed:
        st.success(f"**{gate_verdict.verdict_label}** — {gate_verdict.reason_summary}")
    else:
        st.error(f"**{gate_verdict.verdict_label}** — {gate_verdict.reason_summary}")

    gate_df = pd.DataFrame(
        [
            {
                "檢核關卡": c.rule,
                "結果": "✅ 通過" if c.passed else "❌ 未通過",
                "說明": c.detail,
            }
            for c in gate_verdict.checks
        ]
    )
    st.dataframe(gate_df, use_container_width=True, hide_index=True)
    st.divider()
    if tw_quant is not None:
        st.info(f"**行動方針（{tw_quant.mode}）**：{tw_quant.action_recommendation}")
        tc1, tc2 = st.columns(2)
        with tc1:
            st.markdown("### 📐 五維度量化打分（-10 ～ +10）")
            st.dataframe(pd.DataFrame(tw_quant.dimension_scores), use_container_width=True, hide_index=True)
            st.caption(f"均線大勢：{tech_res.ma_trend_regime} ｜ 結構：{tech_res.price_structure}")
        with tc2:
            p = tw_quant.position_plan
            st.markdown("### 🛡️ 部位控管與風控矩陣")
            st.write(
                f"- **單筆風險上限 ({p.risk_pct}%)**：`NT$ {p.max_loss_amount:,.0f}`\n"
                f"- **建議買進規模**：`{p.suggested_shares:,} 股`（約 `{p.suggested_lots:.2f} 張`）\n"
                f"- **金字塔建倉**：試單 `{p.pyramid_probe_shares:,}` / 加碼 `{p.pyramid_add_shares:,}` / 追擊 `{p.pyramid_chase_shares:,}` 股\n"
                f"- **防守停損（前低/結構）**：`NT$ {p.stop_loss_price:,.2f}`（`-{p.stop_loss_pct:.2f}%`）\n"
                f"- **目標價位**：第一目標 `NT$ {p.target_price_1:,.2f}` ／ 第二目標 `NT$ {p.target_price_2:,.2f}`\n"
                f"- **盈虧比驗證**：`{p.risk_reward_ratio} : 1`（{'✅ 達標 ≥ 2:1' if p.meets_rr_rule else '⚠️ 未達 2:1 門檻，不建議開倉'}）"
            )
        st.divider()

    c_short, c_long = st.columns(2)
    with c_short:
        st.markdown("### ⚡ 短期獲利判斷（數天 ～ 數週）")
        st.info(f"**評估結論**：{assessment.short_term_label}（{assessment.short_term_score} 分）")
        for r in assessment.short_term_reasons:
            st.write(f"- {r}")
        st.markdown(
            f"- **參考停損價（2×ATR）**：`{assessment.suggested_stop_loss:,.2f}`\n"
            f"- **短線參考目標（3×ATR）**：`{assessment.suggested_target:,.2f}`\n"
            f"- **風險報酬比**：`1 : {assessment.risk_reward_ratio}`"
        )

    with c_long:
        st.markdown("### 🏛️ 長期獲利判斷（數季 ～ 數年）")
        st.success(f"**評估結論**：{assessment.long_term_label}（{assessment.long_term_score} 分）")
        st.write(f"- **基本面體質評分**：`{assessment.fundamental_score} / 100`")
        for r in assessment.long_term_reasons:
            st.write(f"- {r}")

    st.divider()
    st.markdown("### 🤖 研究分析備忘錄")
    report_text, used_ai = generate_ai_report(
        symbol=bundle.symbol,
        info=bundle.info,
        tech=tech_res,
        news=news_res,
        assessment=assessment,
        guru_notes=guru_notes,
        api_key=gemini_key,
        tw_quant=tw_quant,
    )
    if used_ai:
        st.caption("✨ 本報告由 Gemini AI 結合量化數據即時生成")
    else:
        st.caption("📐 目前顯示純量化規則分析報告（左側填入 Gemini API Key 可升級 AI 深度解讀）")
    st.markdown(report_text)

with tab_opp:
    st.markdown("### 🎯 1~4 週最具上漲潛力股一鍵篩選 ＋ 手上持股換股建議")
    st.caption(
        "整合技術面、溫斯坦四階段、20 日相對大盤強弱 (RS)、三大法人籌碼／ETF 季調、消息面情緒、3 天財報/除權息避雷與 2:1 盈虧比，幫您一次找出最強波段標的並診斷手上持股是否該汰弱留強。"
    )

    pf_opp = load_portfolio()
    pf_positions_opp = pf_opp.get("positions", [])
    pf_cap_opp = float(pf_opp.get("total_capital") or total_capital)

    o_col1, o_col2 = st.columns([2, 1])
    with o_col1:
        selected_pools = st.multiselect(
            "選擇要海選比對的候選池",
            options=["台股主流精選", "美股主流精選", "我的自選股 (watchlist)"],
            default=["台股主流精選", "我的自選股 (watchlist)"],
            key="opp_pools_select",
        )
        extra_syms_raw = st.text_input(
            "額外加入比對的代碼（逗號分隔，選填）",
            placeholder="例如：3034, 2408, TSM",
            key="opp_extra_syms",
        )
    with o_col2:
        if pf_positions_opp:
            st.success(f"已自動載入帳本 {len(pf_positions_opp)} 檔持股：" + "、".join(str(p.get("symbol")) for p in pf_positions_opp))
            temp_holdings_raw = ""
        else:
            st.info("目前帳本尚未新增持股，您可下方直接輸入手上代碼進行換股測試：")
            temp_holdings_raw = st.text_input(
                "臨時輸入手上持股（逗號分隔，選填）",
                placeholder="例如：2330, 2603, NVDA",
                key="opp_temp_holdings",
            )
        include_pm_light = st.checkbox(
            "同步檢查今日盤前大盤風險燈號（紅／黃燈自動防禦）",
            value=True,
            key="opp_include_pm",
        )

    if st.button("🚀 一鍵篩選 1~4 週最具上漲潛力股 ＋ 換股診斷", type="primary", use_container_width=True, key="btn_run_opp_scan"):
        universe_list = []
        for pool_name in selected_pools:
            if pool_name == "我的自選股 (watchlist)":
                universe_list.extend(load_watchlist())
            else:
                universe_list.extend(SCANNER_UNIVERSE.get(pool_name, []))
        if extra_syms_raw.strip():
            universe_list.extend([s.strip() for s in extra_syms_raw.split(",") if s.strip()])

        effective_holdings = list(pf_positions_opp)
        if not effective_holdings and temp_holdings_raw.strip():
            effective_holdings = [
                {"symbol": s.strip(), "shares": 1000, "avg_cost": 0.0, "mode": "存股模式"}
                for s in temp_holdings_raw.split(",")
                if s.strip()
            ]

        if not universe_list and not effective_holdings:
            st.warning("請至少選擇一個候選池或輸入持股代碼。")
        else:
            prog_bar = st.progress(0.0, text="正在準備多維度數據掃描...")

            def _update_prog(done: int, total: int, sym: str) -> None:
                ratio = min(1.0, done / max(1, total))
                prog_bar.progress(ratio, text=f"正在分析 `{sym}`（{done}/{total}）...")

            scan_result = run_opportunity_and_swap_scan(
                universe_symbols=universe_list,
                holdings=effective_holdings,
                total_capital=pf_cap_opp,
                api_key=gemini_key,
                include_premarket_light=include_pm_light,
                progress_callback=_update_prog,
            )
            prog_bar.empty()
            st.session_state["opp_scan_result"] = scan_result
            st.session_state.pop("opp_ai_brief", None)

    opp_res = st.session_state.get("opp_scan_result")
    if opp_res is None:
        st.info("點擊上方按鈕即可開始海選排序與持股換股診斷（約 10～25 秒完成）。")
    else:
        light_banner = (
            f"**今日大盤風險燈號：{opp_res.risk_light}（風險總分 {opp_res.risk_score:.1f}/100"
            f"{' ｜ ⚡ 已熔斷' if opp_res.circuit_breaker_triggered else ''}）**\n\n"
            f"操作紀律：{opp_res.risk_action}（已掃描 {opp_res.scanned_count} 檔標的，產出時間 {opp_res.generated_at}）"
        )
        if opp_res.risk_light == "紅燈":
            st.error(f"🔴 {light_banner}  \n⚠️ 提醒：紅燈期間以下排行僅供列為未來觀察名單，切勿盲目追價，弱勢持股應優先減碼轉現金。")
        elif opp_res.risk_light == "黃燈":
            st.warning(f"🟡 {light_banner}")
        else:
            st.success(f"🟢 {light_banner}")

        st.markdown("#### 🔄 手上持股換股建議矩陣")
        if not opp_res.swap_recommendations:
            st.info("目前未提供手上持股，因此僅顯示潛力股海選排行（若要換股診斷，請至「💼 持股帳本」新增或於上方輸入臨時持股）。")
        else:
            swap_df = pd.DataFrame(
                [
                    {
                        "原持股": f"{s.holding_symbol} ({s.holding_name[:12]})",
                        "原股評分": s.holding_score,
                        "原股階段": s.holding_stage.split("（")[0],
                        "帳面損益": f"{s.holding_pnl_pct:+.2f}%" if s.holding_pnl_pct is not None else "未提供成本",
                        "決策建議": s.verdict,
                        "推薦替換標的": f"{s.target_symbol}" if s.target_symbol in {"-", "現金部位"} else f"{s.target_symbol} ({s.target_score}分)",
                        "潛力分差": f"{s.score_diff:+.1f}" if s.target_score > 0 else "-",
                        "目標進場 / 停損 / 目標價": (
                            f"{s.target_entry:,.2f} / {s.target_stop:,.2f} / {s.target_tp:,.2f}"
                            if s.target_entry > 0
                            else "-"
                        ),
                        "具體判斷理由": s.reason,
                    }
                    for s in opp_res.swap_recommendations
                ]
            )
            st.dataframe(swap_df, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### 🏆 未來 1~4 週最具上漲潛力排行（綜合評分由高到低）")
        if opp_res.ranked_opportunities:
            opp_df = pd.DataFrame(
                [
                    {
                        "排名": idx + 1,
                        "代碼": op.symbol,
                        "名稱": op.name[:16],
                        "1~4週潛力分": op.potential_score,
                        "行動標籤": op.action_tag,
                        "20日相對大盤": f"{op.rs_20d_vs_benchmark:+.1f}%",
                        "溫斯坦階段": op.weinstein_stage.split("（")[0],
                        "現價": op.latest_close,
                        "參考停損 / 目標": f"{op.stop_loss:,.2f} / {op.target_price:,.2f}",
                        "盈虧比": f"{op.risk_reward_ratio:.2f}:1",
                        "1年回測勝率": f"{op.backtest_win_rate:.1f}%" if op.backtest_win_rate is not None else "-",
                        "籌碼與量能": op.smart_money_note,
                        "3天避雷": "⚠️ " + op.event_summary if op.has_upcoming_event else "安全",
                    }
                    for idx, op in enumerate(opp_res.ranked_opportunities)
                ]
            )
            st.dataframe(opp_df, use_container_width=True, hide_index=True)

            with st.expander("🔍 查看前 3 名潛力股詳細亮點與風險提醒"):
                for op in opp_res.ranked_opportunities[:3]:
                    st.markdown(f"**{op.symbol} — {op.name}**（綜合 `{op.potential_score}` 分｜{op.action_tag}）")
                    if op.highlights:
                        st.write("✨ 優勢亮點：" + "；".join(op.highlights))
                    if op.warnings:
                        st.write("⚠️ 風險提醒：" + "；".join(op.warnings))
                    st.write("")

        st.divider()
        st.markdown("#### 🐻 未來 1~4 週做空獲利前 10 名排行與進退場矩陣")
        st.caption(
            "依據溫斯坦第四階段空頭結構、20 日相對大盤弱勢 (RS)、三大法人／量價流出與避開 RSI ≤ 25 地板追空及 3 天除權息強制回補所篩選之做空候選排行。"
        )
        short_top10 = (opp_res.ranked_short_opportunities or [])[:10]
        if short_top10:
            short_df = pd.DataFrame(
                [
                    {
                        "做空排名": idx + 1,
                        "代碼": sop.symbol,
                        "名稱": sop.name[:14],
                        "做空潛力分": sop.short_score,
                        "做空標籤": sop.short_tag,
                        "20日相對大盤": f"{sop.rs_20d_vs_benchmark:+.1f}%",
                        "溫斯坦階段": sop.weinstein_stage.split("（")[0],
                        "RSI(14)": sop.rsi_14,
                        "現價": sop.latest_close,
                        "建議進場放空策略": sop.entry_strategy,
                        "強制防嘎空停損": f"{sop.short_stop_loss:,.2f} (+{sop.short_stop_pct:.1f}%)",
                        "目標回補價 (T1/T2)": f"{sop.short_target_1:,.2f} / {sop.short_target_2:,.2f}",
                        "盈虧比": f"{sop.short_rr_ratio:.2f}:1",
                        "移動回補線": sop.trailing_cover_rule,
                        "籌碼與量能": sop.smart_money_note,
                    }
                    for idx, sop in enumerate(short_top10)
                ]
            )
            st.dataframe(short_df, use_container_width=True, hide_index=True)

            with st.expander("🛡️ 查看前 5 名做空標的之做空依據與防嘎空警示"):
                for sop in short_top10[:5]:
                    st.markdown(f"**{sop.symbol} — {sop.name}**（做空 `{sop.short_score}` 分｜{sop.short_tag}）")
                    if sop.reasons:
                        st.write("📉 做空依據：" + "；".join(sop.reasons))
                    if sop.squeeze_warnings:
                        st.write("🚨 防嘎空／禁忌提醒：" + "；".join(sop.squeeze_warnings))
                    st.write(f"🎯 進場：{sop.entry_strategy} ｜ 停損：`{sop.short_stop_loss:,.2f}` ｜ 移動回補：{sop.trailing_cover_rule}")
                    st.write("")
        else:
            st.info("暫無做空候選資料。")

        with st.expander("📖 為什麼可以做空？做空獲利原理與安全進退場教學"):
            st.markdown(SHORT_SELLING_GUIDE)

        if opp_res.failed_symbols:
            st.caption(f"以下代碼本次無法取得資料已自動略過：{', '.join(opp_res.failed_symbols)}")

        st.divider()
        if st.button("🤖 生成本週換股與波段佈局簡報", key="btn_opp_ai_brief"):
            with st.spinner("正在彙整 Top 5 潛力股與換股行動計畫..."):
                st.session_state["opp_ai_brief"] = generate_ai_swap_brief(
                    opp_res, api_key=gemini_key
                )
        if st.session_state.get("opp_ai_brief"):
            st.markdown(st.session_state["opp_ai_brief"])

with tab_rebound:
    st.markdown("### ⚡ 大盤與個股反攻點偵測 ＋ 跌深搶反彈雷達")
    st.caption(
        "專門追蹤「站穩 5 日線 (5MA) ＋ 帶量回補向下跳空缺口」的短線逆勢反攻訊號，自動提供半倉短打股數（單筆風險 ≤ 0.75%）與近 3 日低點硬停損。"
    )

    rb_c1, rb_c2 = st.columns([2, 1])
    with rb_c1:
        rb_pools = st.multiselect(
            "選擇掃描候選池",
            options=["台股主流精選", "美股主流精選", "我的自選股 (watchlist)"],
            default=["台股主流精選", "我的自選股 (watchlist)"],
            key="rb_pools_select",
        )
    with rb_c2:
        rb_extra = st.text_input(
            "額外加入標的（逗號分隔，選填）",
            placeholder="例如：3034, 2408, TSM",
            key="rb_extra_syms",
        )

    if st.button("⚡ 一鍵掃描大盤與個股反攻點", type="primary", use_container_width=True, key="btn_run_rebound"):
        rb_syms = []
        for pname in rb_pools:
            if pname == "我的自選股 (watchlist)":
                rb_syms.extend(load_watchlist())
            else:
                rb_syms.extend(SCANNER_UNIVERSE.get(pname, []))
        if rb_extra.strip():
            rb_syms.extend([s.strip() for s in rb_extra.split(",") if s.strip()])

        pf_rb = load_portfolio()
        rb_cap = float(pf_rb.get("total_capital") or total_capital)
        rb_prog = st.progress(0.0, text="正在掃描大盤與個股跳空缺口與 5MA 站穩狀態...")

        def _rb_prog(done: int, total: int, sym: str) -> None:
            rb_prog.progress(min(1.0, done / max(1, total)), text=f"正在掃描 `{sym}`（{done}/{total}）...")

        st.session_state["rebound_scan_result"] = scan_market_and_stocks_rebound(
            symbols=rb_syms,
            total_capital=rb_cap,
            progress_callback=_rb_prog,
        )
        rb_prog.empty()

    rb_res = st.session_state.get("rebound_scan_result")
    if rb_res is None:
        st.info("點擊上方按鈕即可一鍵檢視台指大盤 (`^TWII`)、費半 (`^SOX`) 及個股是否出現「站穩 5MA / 回補缺口」反攻點。")
    else:
        st.markdown(f"#### 🧭 大盤反攻溫度計（掃描時間：`{rb_res['generated_at']}`）")
        bench_list = rb_res.get("market_benchmarks", [])
        if bench_list:
            b_cols = st.columns(len(bench_list))
            for idx, b_sig in enumerate(bench_list):
                with b_cols[idx]:
                    st.markdown(f"**{b_sig.name} (`{b_sig.symbol}`)**")
                    if "第3階" in b_sig.rebound_stage or "第2階" in b_sig.rebound_stage:
                        st.success(f"{b_sig.rebound_stage}（{b_sig.rebound_score:.0f} 分）")
                    elif "禁止接刀" in b_sig.rebound_stage:
                        st.error(f"{b_sig.rebound_stage}（{b_sig.rebound_score:.0f} 分）")
                    else:
                        st.info(f"{b_sig.rebound_stage}（{b_sig.rebound_score:.0f} 分）")
                    b_extra_lines = ""
                    if getattr(b_sig, "key_support_price", 0.0) > 0:
                        b_extra_lines += (
                            f"\n- 底部與假跌破偵測：{getattr(b_sig, 'bottom_pattern', '')} ｜ "
                            f"{getattr(b_sig, 'false_breakdown_status', '')}"
                        )
                    if getattr(b_sig, "ma60_resistance_alert", ""):
                        b_extra_lines += f"\n- 季線反壓提醒：{getattr(b_sig, 'ma60_resistance_alert', '')}"
                    st.write(
                        f"- 最新收盤：`{b_sig.latest_close:,.2f}` ｜ 20MA 乖離：`{b_sig.bias_20d_pct:+.1f}%` ｜ 連站 5MA：`{b_sig.days_above_ma5}` 日\n"
                        f"- 缺口狀態：{b_sig.gap_status}\n"
                        f"- 止跌關鍵防守：`{b_sig.stop_loss_price:,.2f}` ｜ 反彈壓力目標：`{b_sig.target_1:,.2f}`"
                        f"{b_extra_lines}"
                    )

        st.divider()
        st.markdown("#### 🎯 個股跌深反攻／搶反彈排行（半倉短打 0.75% 風險控管）")
        stock_sigs = rb_res.get("stock_signals", [])
        only_leaders = st.checkbox(
            "🛡️ 僅顯示「大盤破底抗跌領頭羊」或「假跌破洗盤」標的",
            key="rb_only_leaders",
        )
        display_sigs = (
            [
                s
                for s in stock_sigs
                if getattr(s, "is_resilient_leader", False)
                or (
                    "假跌破" in getattr(s, "false_breakdown_status", "")
                    and "違反" not in getattr(s, "false_breakdown_status", "")
                )
            ]
            if only_leaders
            else stock_sigs
        )
        if display_sigs:
            rb_df = pd.DataFrame(
                [
                    {
                        "排名": i + 1,
                        "代碼": s.symbol,
                        "名稱": s.name[:14],
                        "抗跌領頭羊": "🛡️ 抗跌領頭羊" if getattr(s, "is_resilient_leader", False) else "-",
                        "反彈分": s.rebound_score,
                        "反攻階梯": s.rebound_stage,
                        "底部型態與支撐": (
                            f"{getattr(s, 'bottom_pattern', '')} ({getattr(s, 'key_support_price', 0.0):,.2f})"
                            if getattr(s, "key_support_price", 0.0) > 0
                            else "-"
                        ),
                        "假跌破／季線反壓提醒": (
                            getattr(s, "ma60_resistance_alert", "")
                            if getattr(s, "hit_ma60_resistance", False)
                            else getattr(s, "false_breakdown_status", "-")
                        ),
                        "20MA乖離": f"{s.bias_20d_pct:+.1f}%",
                        "RSI(14)": s.rsi_14,
                        "連站5MA": f"{s.days_above_ma5}日",
                        "跳空缺口狀態": s.gap_status,
                        "現價": s.latest_close,
                        "3日低點停損": f"{s.stop_loss_price:,.2f} (-{s.stop_loss_pct:.1f}%)",
                        "短打目標(T1/T2)": f"{s.target_1:,.2f} / {s.target_2:,.2f}",
                        "盈虧比": f"{s.rebound_rr_ratio:.2f}:1",
                        "半倉建議股數": f"{s.suggested_half_shares:,}",
                    }
                    for i, s in enumerate(display_sigs)
                ]
            )
            st.dataframe(rb_df, use_container_width=True, hide_index=True)

            with st.expander("🔍 查看前 5 名反攻雷達標的詳細判讀與風控建議"):
                for s in display_sigs[:5]:
                    st.markdown(f"**{s.symbol} — {s.name}**（{s.rebound_stage}｜`{s.rebound_score}` 分）")
                    st.write(f"📌 操作建議：{s.action_advice}")
                    if s.reasons:
                        st.write("✨ 支撐依據：" + "；".join(s.reasons))
                    if s.warnings:
                        st.write("⚠️ 風險警告：" + "；".join(s.warnings))
                    st.write("")
        elif stock_sigs and only_leaders:
            st.info("目前掃描池中暫無符合「大盤破底抗跌領頭羊 / 假跌破洗盤」條件之標的，取消勾選可檢視完整排行。")

        if rb_res.get("failed_symbols"):
            st.caption(f"以下代碼本次無法取得資料已略過：{', '.join(rb_res['failed_symbols'])}")

    st.divider()
    with st.expander("📖 反攻點怎麼看？5MA、回補缺口與搶反彈鐵律教學"):
        st.markdown(REBOUND_TRADING_GUIDE)

with tab2:
    cur_rb = analyze_rebound_setup(
        df=bundle.history,
        symbol=bundle.symbol,
        name=str(bundle.info.get("name", bundle.symbol)),
        market=bundle.market,
        total_capital=float(total_capital),
    )
    fig = _build_price_chart(tech_res.df, bundle.symbol, sub_indicator, rebound_sig=cur_rb)
    st.plotly_chart(fig, use_container_width=True)

    if st.toggle("⚡ 展開今日盤中 5 分 K 與均價線 (VWAP)", value=False, key="show_intraday_vwap"):
        df_5m = fetch_intraday_5m(bundle.symbol)
        if df_5m.empty:
            st.info("目前尚未取得今日 5 分 K 盤中資料（可能尚未開盤、休市或暫無分時資料）。")
        else:
            fig_5m = go.Figure()
            fig_5m.add_trace(
                go.Scatter(
                    x=df_5m.index,
                    y=df_5m["Close"],
                    name="5 分 K 收盤價",
                    line=dict(color="#42a5f5", width=2.0),
                )
            )
            fig_5m.add_trace(
                go.Scatter(
                    x=df_5m.index,
                    y=df_5m["VWAP"],
                    name="當日均價線 (VWAP)",
                    line=dict(color="#ffa726", width=1.8, dash="dash"),
                )
            )
            fig_5m.update_layout(
                title=f"{bundle.symbol} 今日 5 分 K 走勢 vs 當日均價線 (VWAP)",
                height=340,
                margin=dict(l=20, r=20, t=45, b=20),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_5m, width="stretch")
            last_5m_c = float(df_5m["Close"].iloc[-1])
            last_vwap = float(df_5m["VWAP"].iloc[-1])
            vwap_diff_pct = (last_5m_c / last_vwap - 1.0) * 100.0 if last_vwap > 0 else 0.0
            if last_5m_c >= last_vwap:
                st.success(
                    f"📈 目前最新價 `{last_5m_c:,.2f}` 站上當日 VWAP 均價線 (`{last_vwap:,.2f}`，{vwap_diff_pct:+.2f}%)，盤中買盤較佔優勢。"
                )
            else:
                st.warning(
                    f"📉 目前最新價 `{last_5m_c:,.2f}` 位於當日 VWAP 均價線 (`{last_vwap:,.2f}`，{vwap_diff_pct:+.2f}%) 下方，盤中仍受壓於當日平均成本。"
                )

    sup_summary = (
        f"{cur_rb.bottom_pattern}（{cur_rb.support_source}：`{cur_rb.key_support_price:,.2f}`）"
        if cur_rb.key_support_price > 0
        else "資料不足"
    )
    st.info(
        f"**⚡ 反攻與跳空缺口即時偵測**：{cur_rb.rebound_stage} ｜ "
        f"20MA 乖離 `{cur_rb.bias_20d_pct:+.1f}%` ｜ 連站 5MA `{cur_rb.days_above_ma5}` 日 ｜ "
        f"缺口狀態：{cur_rb.gap_status}  \n"
        f"**📐 關鍵支撐與假跌破偵測**：{sup_summary} ｜ {cur_rb.false_breakdown_status}"
    )
    if cur_rb.hit_ma60_resistance and cur_rb.ma60_resistance_alert:
        st.warning(cur_rb.ma60_resistance_alert)
    elif cur_rb.ma60_resistance_alert:
        st.caption(f"📐 {cur_rb.ma60_resistance_alert}")

    st.markdown("### 技術訊號明細")
    st.dataframe(pd.DataFrame(tech_res.signals), use_container_width=True, hide_index=True)

    st.divider()
    with st.expander("📖 線圖分析怎麼看？K 線、均線、布林通道與副圖指標教學", expanded=True):
        st.markdown(CHART_READING_GUIDE)

with tab3:
    n1, n2, n3 = st.columns(3)
    n1.metric("利多新聞數", f"{news_res.pos_count} 則")
    n2.metric("中性新聞數", f"{news_res.neutral_count} 則")
    n3.metric("利空新聞數", f"{news_res.neg_count} 則")

    st.markdown("### 近期相關新聞整理")
    if not news_res.items:
        st.warning("目前暫無近期新聞資料。")
    else:
        for item in news_res.items:
            badge = "🟢 利多" if item.sentiment_label == "利多" else ("🔴 利空" if item.sentiment_label == "利空" else "⚪ 中性")
            link_md = f"[{item.title}]({item.link})" if item.link else item.title
            st.markdown(f"- **{badge}** ｜ {link_md}  \n  <small>來源：{item.source} ｜ 時間：{item.published}</small>", unsafe_allow_html=True)

with tab4:
    if bundle.market == "US":
        st.markdown("### 🏆 名人 / 機構 13F 交叉比對")
        st.caption("註：美國 SEC 13F 季報於每季結束後 45 天內申報，適合觀察長線佈局，不建議作為短線即時跟單依據。")
        if bundle.symbol.startswith("^"):
            st.info("大盤指數無單一公司 13F 交叉比對。")
        elif guru_matches:
            st.success(f"共有 {len(guru_matches)} 位追蹤大師的最新 13F 前 25 大持倉包含 `{bundle.symbol}`：")
            st.dataframe(pd.DataFrame(guru_matches), use_container_width=True, hide_index=True)
        else:
            st.info("目前追蹤的知名機構前 25 大持倉中，尚未出現此檔股票。")

        st.divider()
        st.markdown("### 📋 瀏覽投資大師最新 13F 前十大持倉")
        inv_names = [i["name"] for i in FAMOUS_INVESTORS_13F]
        chosen_name = st.selectbox("選擇想查看的機構", options=inv_names)
        chosen_inv = next(i for i in FAMOUS_INVESTORS_13F if i["name"] == chosen_name)
        if st.button("讀取該機構 13F 持倉明細"):
            with st.spinner("正在向 SEC EDGAR 查詢最新 13F 申報..."):
                res_13f = fetch_investor_13f(chosen_inv, top_n=10)
            if res_13f.error:
                st.error(res_13f.error)
            else:
                st.write(f"**申報日期**：`{res_13f.filing_date}` ｜ **持倉基準日**：`{res_13f.report_date}` ｜ **風格**：{res_13f.style}")
                df_13f = pd.DataFrame(
                    [
                        {
                            "公司名稱": h.issuer,
                            "CUSIP": h.cusip,
                            "持倉股數": f"{h.shares:,}",
                            "申報市值(千美元)": f"{h.value_thousands:,}",
                        }
                        for h in res_13f.top_holdings
                    ]
                )
                st.dataframe(df_13f, use_container_width=True, hide_index=True)
    else:
        is_market_total = bool(tw_flows and tw_flows.get("is_market_total"))
        unit = tw_flows.get("unit", "張") if tw_flows else "張"
        title_text = (
            "### 🏦 台股大盤近 20 日三大法人買賣超追蹤（億元）"
            if is_market_total
            else "### 🏦 台股近 20 日三大法人買賣超追蹤"
        )
        st.markdown(title_text)
        if tw_flows and not tw_flows.get("error"):
            s = tw_flows["summary"]
            f1, f2, f3 = st.columns(3)
            if is_market_total:
                f1.metric("外資 20 日合計", f"{s['外資合計']:,.2f} {unit}")
                f2.metric("投信 20 日合計", f"{s['投信合計']:,.2f} {unit}")
                f3.metric("自營商 20 日合計", f"{s['自營商合計']:,.2f} {unit}")
            else:
                f1.metric("外資 20 日合計", f"{s['外資合計(張)']:,} {unit}")
                f2.metric("投信 20 日合計", f"{s['投信合計(張)']:,} {unit}")
                f3.metric("自營商 20 日合計", f"{s['自營商合計(張)']:,} {unit}")

            df_flow = pd.DataFrame(tw_flows["records"])
            fig_flow = go.Figure()
            for col, color in [("外資", "#42a5f5"), ("投信", "#ef5350"), ("自營商", "#ffa726")]:
                fig_flow.add_trace(go.Bar(x=df_flow["日期"], y=df_flow[col], name=col, marker_color=color))
            fig_flow.update_layout(barmode="relative", title=f"三大法人每日淨買賣超（{unit}）", height=380)
            st.plotly_chart(fig_flow, use_container_width=True)
        else:
            st.warning(tw_flows.get("error", "無法取得三大法人資料"))

with tab5:
    st.markdown("### 🚨 每日盤前消息面與風險預警")
    st.caption(
        "整合台灣財經 RSS（鉅亨網／Google News）、隔夜費城半導體 (^SOX)、美元兌台幣 (TWD=X) 與 `data/macro_events.json` 總經行事曆。"
    )
    if st.button("🔄 執行今日盤前風險掃描", type="primary", key="btn_premarket_scan"):
        with st.spinner("正在抓取財經新聞、隔夜美股半導體/VIX/匯率、CNN 恐懼指標與 TWSE 官方盤後資料..."):
            st.session_state["premarket_report"] = run_daily_premarket_monitor(
                api_key=gemini_key
            )
            st.session_state["twse_sector_flow"] = fetch_twse_sector_flow()
            st.session_state["twse_margin_summary"] = fetch_twse_margin_summary()

    pm_report = st.session_state.get("premarket_report")
    twse_sector = st.session_state.get("twse_sector_flow")
    twse_margin = st.session_state.get("twse_margin_summary")
    if pm_report is None:
        st.info("點擊上方「執行今日盤前風險掃描」即可產出今日盤前風險燈號與結構化報告。")
    else:
        cb_tag = " ｜ ⚡ 已觸發熔斷機制" if pm_report.circuit_breaker_triggered else ""
        banner_text = (
            f"**{pm_report.risk_light}（風險總分 {pm_report.risk_score:.1f}/100{cb_tag}）**\n\n"
            f"行動建議：{pm_report.risk_action}  \n判定依據：{pm_report.risk_reason}"
        )
        if pm_report.risk_light == "紅燈":
            st.error(f"🔴 {banner_text}")
        elif pm_report.risk_light == "黃燈":
            st.warning(f"🟡 {banner_text}")
        else:
            st.success(f"🟢 {banner_text}")

        ov = pm_report.overnight
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("風險總分 (0~100)", f"{pm_report.risk_score:.1f}")
        k2.metric(
            "隔夜費半 (^SOX)",
            f"{ov.sox_close:,.2f}" if ov.sox_close is not None else "查無",
            f"{ov.sox_change_pct:+.2f}%" if ov.sox_change_pct is not None else None,
        )
        k3.metric(
            "前日外資買賣超",
            f"{ov.foreign_net_billion:+,.2f} 億" if ov.foreign_net_billion is not None else "查無",
            ov.foreign_date if ov.foreign_date != "查無" else None,
        )
        k4.metric(
            "美元兌台幣 (TWD=X)",
            f"{ov.twd_close:.3f}" if ov.twd_close is not None else "查無",
            f"{ov.twd_change_pct:+.2f}%" if ov.twd_change_pct is not None else None,
        )
        k5.metric("AI 情緒分數 (-5~+5)", f"{pm_report.sentiment.sentiment_score:+d}")

        st.markdown("#### 🧭 美股市場極值情緒（VIX 恐慌指數 ＋ CNN 恐懼貪婪指數）")
        v1, v2, v3 = st.columns([1, 1, 2])
        v1.metric(
            "CBOE VIX (^VIX)",
            f"{ov.vix_close:.2f}" if ov.vix_close is not None else "查無",
            f"{ov.vix_change_pct:+.2f}%" if ov.vix_change_pct is not None else None,
        )
        v2.metric(
            "CNN 恐懼貪婪指數",
            f"{ov.fear_greed_score:.1f}" if ov.fear_greed_score is not None else "暫無法取得",
            ov.fear_greed_rating or None,
        )
        with v3:
            for sig in evaluate_market_extreme_signal(ov.vix_close, ov.vix_ma50, ov.fear_greed_score):
                st.write(sig)

        if pm_report.risk_breakdown:
            st.markdown("#### 📊 四維度風險分拆解（0~100，越高代表風險越大）")
            bd = pm_report.risk_breakdown
            bd_df = pd.DataFrame(
                [
                    {"風險維度": "1. 隔夜費半 (^SOX)", "權重": "30%", "風險分": bd.get("sox", 0)},
                    {"風險維度": "2. 前日外資籌碼", "權重": "25%", "風險分": bd.get("foreign", 0)},
                    {"風險維度": "3. 新台幣匯率 (USD/TWD)", "權重": "20%", "風險分": bd.get("fx", 0)},
                    {"風險維度": "4. 新聞情緒量化", "權重": "25%", "風險分": bd.get("news", 0)},
                ]
            )
            st.dataframe(bd_df, use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### 🏦 TWSE 證交所官方類股資金佔比與大盤融資（盤後統計）")
        tw1, tw2 = st.columns([3, 2])
        with tw1:
            if twse_sector and not twse_sector.get("error"):
                st.caption(f"資料日期：{twse_sector['date']} ｜ 基準總成交金額：{twse_sector['total_amount_yi']:,.2f} 億元")
                for al in twse_sector.get("alerts", []):
                    st.warning(f"⚠️ {al}")
                st.dataframe(
                    pd.DataFrame(twse_sector["sectors"][:15]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info((twse_sector or {}).get("error", "暫無類股資金佔比資料"))
        with tw2:
            if twse_margin and not twse_margin.get("error"):
                st.caption(f"資料日期：{twse_margin['date']}")
                if twse_margin.get("margin_amount_yi") is not None:
                    st.metric(
                        "大盤融資餘額",
                        f"{twse_margin['margin_amount_yi']:,.2f} 億元",
                        f"{twse_margin['margin_diff_yi']:+.2f} 億元" if twse_margin.get("margin_diff_yi") is not None else None,
                    )
                st.dataframe(
                    pd.DataFrame(twse_margin["items"]),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info((twse_margin or {}).get("error", "暫無大盤信用交易資料"))

        c_risk, c_sector = st.columns(2)
        with c_risk:
            st.markdown("#### ⚠️ 核心風險摘要（最多 3 點）")
            for r in pm_report.sentiment.key_risks:
                st.write(f"- {r}")
        with c_sector:
            st.markdown("#### 🏭 受影響產業族群")
            st.write("、".join(pm_report.sentiment.affected_sectors) or "無")
            st.caption(pm_report.sentiment.note)

        if pm_report.upcoming_events:
            st.markdown("#### 📅 未來 3 天重大總經事件")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "日期": e.date,
                            "距離天數": f"{e.days_until} 天後",
                            "事件名稱": e.event,
                            "重要度": e.importance,
                            "影響說明": e.impact_note,
                        }
                        for e in pm_report.upcoming_events
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("📄 查看完整盤前報告與 JSON 結構（Google Sheets / Webhook 匯出格式）"):
            st.markdown(pm_report.markdown_summary)
            st.json(pm_report.to_dict())

with tab6:
    st.markdown(f"### 🧪 策略回測與勝率驗證：`{bundle.symbol}`")
    st.caption(
        "採用無未來函數設計（以前一日收盤指標決定次日開盤成交），並自動內扣台股手續費與證交稅（0.1425% × 2 + 0.3%）或美股交易費。"
    )
    if len(bundle.history) < 120:
        st.info("提示：目前線圖週期較短（交易日少於 120 天），建議於左側欄將「線圖觀察週期」切換為 **2 年**，可取得更具統計參考性的勝率樣本。")

    b_col1, b_col2 = st.columns([2, 1])
    with b_col1:
        chosen_strategy = st.selectbox("選擇回測策略", options=STRATEGY_OPTIONS)
    with b_col2:
        bt_capital = st.number_input(
            "回測初始資金",
            min_value=100_000,
            max_value=100_000_000,
            value=int(total_capital),
            step=100_000,
            key="bt_capital_input",
        )

    bt = run_backtest(
        bundle.history,
        strategy_name=chosen_strategy,
        initial_capital=float(bt_capital),
        market=bundle.market,
    )

    r1, r2, r3, r4, r5, r6 = st.columns(6)
    r1.metric("策略總報酬", f"{bt.total_return_pct:+.2f}%", f"對比買進持有 {bt.buy_hold_return_pct:+.2f}%")
    r2.metric("勝率", f"{bt.win_rate_pct:.1f}%", f"共 {bt.total_trades} 筆交易")
    r3.metric("獲利因子", f"{bt.profit_factor:.2f}")
    r4.metric("夏普值 (Sharpe)", f"{bt.sharpe_ratio:.2f}")
    r5.metric("最大回撤 (MDD)", f"{bt.max_drawdown_pct:.2f}%")
    r6.metric("平均勝 / 敗報酬", f"{bt.avg_win_pct:+.1f}% / {bt.avg_loss_pct:+.1f}%")

    fig_eq = go.Figure()
    fig_eq.add_trace(
        go.Scatter(
            x=bt.equity_curve.index,
            y=bt.equity_curve["Strategy_Equity"],
            name=chosen_strategy,
            line=dict(color="#ef5350", width=2.2),
        )
    )
    fig_eq.add_trace(
        go.Scatter(
            x=bt.equity_curve.index,
            y=bt.equity_curve["BuyHold_Equity"],
            name="買進持有 (Buy & Hold)",
            line=dict(color="#42a5f5", width=1.8, dash="dot"),
        )
    )
    fig_eq.update_layout(
        title=f"{bundle.symbol} 策略淨值曲線 vs. 買進持有",
        height=400,
        margin=dict(l=20, r=20, t=45, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_eq, use_container_width=True)

    st.markdown("#### 📋 逐筆模擬交易明細")
    if bt.trades:
        st.dataframe(pd.DataFrame(bt.trades), use_container_width=True, hide_index=True)
    else:
        st.info("此觀察週期內未觸發進場條件（可於左側將週期切換為 2 年以觀察更多交易機會）。")

with tab7:
    st.markdown("### 💼 我的持股帳本與自動退場／減碼裁判")
    st.caption(
        "持久化儲存於 `data/portfolio.json`，結合今日大盤風險燈號（紅燈上限 30% / 黃燈 55% / 綠燈 85%）與個股技術結構，自動判定續抱、移動停利、紅燈減碼或立即停損。"
    )

    pf = load_portfolio()
    pm_state_tab7 = st.session_state.get("premarket_report")
    light_now = pm_state_tab7.risk_light if pm_state_tab7 is not None else "綠燈"
    max_limit_now = LIGHT_EXPOSURE_LIMITS.get(light_now, 85.0)

    if pm_state_tab7 is None:
        st.caption("💡 尚未執行『🚨 盤前風險預警』掃描，目前大盤風險燈號預設為「綠燈」；執行掃描後將自動連動真實燈號上限。")

    cap_col1, cap_col2 = st.columns([2, 1])
    with cap_col1:
        pf_capital_input = st.number_input(
            "帳本總投入資金基準 (NTD)",
            min_value=100_000,
            max_value=200_000_000,
            value=int(pf.get("total_capital", 1_000_000)),
            step=100_000,
            key="pf_total_cap_input",
        )
    with cap_col2:
        st.write("")
        st.write("")
        if st.button("💾 儲存總資金基準", key="btn_save_pf_cap"):
            pf["total_capital"] = float(pf_capital_input)
            save_portfolio(pf)
            st.success("已更新總資金基準至 `data/portfolio.json`")

    st.divider()
    with st.expander("➕ 新增或更新持股部位", expanded=len(pf.get("positions", [])) == 0):
        f_c1, f_c2, f_c3, f_c4 = st.columns(4)
        new_sym = f_c1.text_input("股票代碼", value=bundle.symbol, key="pf_sym_input")
        new_shares = f_c2.number_input("持有股數（1 張 = 1000 股）", min_value=1, value=1000, step=100, key="pf_shares_input")
        new_cost = f_c3.number_input("平均買進成本", min_value=0.01, value=float(round(tech_res.latest_close, 2)), step=1.0, key="pf_cost_input")
        new_mode = f_c4.selectbox("操作模式", options=["存股模式", "短線模式"], key="pf_mode_input")
        new_note = st.text_input("備註（進場理由或防守重點，選填）", key="pf_note_input")

        if st.button("✅ 寫入持股帳本", type="primary", key="btn_upsert_pos"):
            if new_sym.strip():
                upsert_position(
                    symbol=new_sym,
                    shares=int(new_shares),
                    avg_cost=float(new_cost),
                    mode=new_mode,
                    note=new_note,
                )
                st.success(f"已將 `{new_sym.strip().upper()}` 儲存至持股帳本！")
                st.rerun()

    pf = load_portfolio()
    positions_list = pf.get("positions", [])
    if not positions_list:
        st.info("目前持股帳本為空，請於上方表單新增持股，即可啟用全持股自動退場掃描。")
    else:
        st.markdown("#### 📋 目前帳本持股清單")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "代碼": p.get("symbol"),
                        "股數": p.get("shares"),
                        "平均成本": p.get("avg_cost"),
                        "紀錄最高價": p.get("highest_price"),
                        "模式": p.get("mode"),
                        "建倉日": p.get("entry_date"),
                        "備註": p.get("note", ""),
                    }
                    for p in positions_list
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

        del_col1, del_col2 = st.columns([2, 1])
        with del_col1:
            del_sym = st.selectbox(
                "選擇要移除（已出清）的持股",
                options=[p.get("symbol") for p in positions_list],
                key="pf_del_select",
            )
        with del_col2:
            st.write("")
            st.write("")
            if st.button("🗑️ 移除該筆持股", key="btn_del_pos"):
                remove_position(str(del_sym))
                st.success(f"已從帳本移除 `{del_sym}`")
                st.rerun()

        st.divider()
        if st.button("🔍 掃描所有持股進退場訊號", type="primary", key="btn_scan_all_exits"):
            with st.spinner("正在逐一抓取持股最新收盤價、均線、關鍵前低與法人／ETF 狀態..."):
                latest_prices_map = {}
                tech_cache_map = {}
                etf_status_map = {}

                for pos in positions_list:
                    psym = str(pos.get("symbol", "")).upper()
                    pbundle = fetch_stock_bundle(psym, period="1y")
                    if pbundle is None:
                        latest_prices_map[psym] = float(pos.get("avg_cost", 0.0))
                        continue
                    ptech = analyze_technicals(pbundle.history)
                    latest_prices_map[psym] = ptech.latest_close
                    tech_cache_map[psym] = (pbundle, ptech)

                    # 同步更新帳本最高價紀錄，供移動停利使用
                    old_h = float(pos.get("highest_price") or pos.get("avg_cost", 0.0))
                    if ptech.latest_close > old_h:
                        pos["highest_price"] = round(ptech.latest_close, 2)

                    if pbundle.market == "TW":
                        p_flows = fetch_tw_institutional_flows(pbundle.symbol, days=20)
                        p_etf_status, _, _ = evaluate_etf_rebalance(ptech, p_flows)
                        etf_status_map[psym] = p_etf_status
                    else:
                        etf_status_map[psym] = ""

                save_portfolio(pf)
                exposure = evaluate_portfolio_exposure(
                    positions_list,
                    latest_prices_map,
                    float(pf.get("total_capital", pf_capital_input)),
                    light_now,
                )

                verdicts = []
                for pos in positions_list:
                    psym = str(pos.get("symbol", "")).upper()
                    if psym not in tech_cache_map:
                        continue
                    _, ptech = tech_cache_map[psym]
                    latest_row_p = ptech.df.iloc[-1]
                    sup_p = detect_support_and_false_breakdown(ptech.df, lookback=60)
                    ma60_p = detect_ma60_resistance(ptech.df)
                    v = evaluate_exit_verdict(
                        pos=pos,
                        latest_price=ptech.latest_close,
                        sma10=float(latest_row_p["SMA_10"]),
                        sma50=float(latest_row_p["SMA_50"]),
                        swing_low=ptech.key_swing_low,
                        weinstein_stage=ptech.weinstein_stage,
                        risk_light=light_now,
                        is_over_exposed=exposure["is_over_exposed"],
                        etf_status=etf_status_map.get(psym, ""),
                        vol_ratio=float(sup_p["latest_vol_ratio"]),
                        breakdown_count=int(sup_p["breakdown_count"]),
                        ma60_resistance_hit=bool(ma60_p["hit_ma60_resistance"]),
                        sma60=float(ma60_p["sma60"]),
                    )
                    verdicts.append(v)

                st.session_state["portfolio_scan_result"] = {
                    "exposure": exposure,
                    "verdicts": verdicts,
                    "light": light_now,
                    "limit": max_limit_now,
                }

        scan_res = st.session_state.get("portfolio_scan_result")
        if scan_res is not None:
            exp = scan_res["exposure"]
            e1, e2, e3, e4 = st.columns(4)
            e1.metric("總市值", f"{exp['total_market_value']:,.0f}")
            e2.metric("總未實現損益", f"{exp['total_pnl']:+,.0f}", f"{exp['total_pnl_pct']:+.2f}%")
            e3.metric(
                f"目前持股水位 ({scan_res['light']}上限 {scan_res['limit']:.0f}%)",
                f"{exp['exposure_pct']:.1f}%",
                "超標需減碼" if exp["is_over_exposed"] else "水位安全",
            )
            e4.metric(
                "需減碼 / 剩餘可買額度",
                f"-{exp['excess_amount']:,.0f}" if exp["is_over_exposed"] else f"+{exp['available_cash_for_entry']:,.0f}",
            )

            verdicts_list = scan_res["verdicts"]
            if verdicts_list:
                st.markdown("#### ⚖️ 各持股自動退場／減碼裁判結果")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "代碼": v.symbol,
                                "裁判行動": v.action,
                                "建議賣出股數": v.suggested_sell_shares,
                                "現價 / 成本": f"{v.latest_price:,.2f} / {v.avg_cost:,.2f}",
                                "未實現損益": f"{v.pnl_amount:+,.0f} ({v.pnl_pct:+.2f}%)",
                                "移動防守價": v.trailing_stop_price,
                                "溫斯坦階段": v.stage,
                                "判定依據": v.reason,
                            }
                            for v in verdicts_list
                        ]
                    ),
                    use_container_width=True,
                    hide_index=True,
                )

    st.divider()
    with st.expander("💾 雲端備份與還原（解決免費雲端容器重啟重置帳本）"):
        st.caption("若部署於免費雲端空間，建議更新持股後下載 JSON 備份；容器重啟時直接上傳即可一秒還原。")
        bk_c1, bk_c2 = st.columns(2)
        with bk_c1:
            current_pf_json = json.dumps(load_portfolio(), ensure_ascii=False, indent=2)
            st.download_button(
                "⬇️ 匯出持股備份 (JSON)",
                data=current_pf_json,
                file_name="portfolio_backup.json",
                mime="application/json",
                use_container_width=True,
            )
        with bk_c2:
            uploaded_pf = st.file_uploader(
                "⬆️ 匯入還原持股 JSON",
                type=["json"],
                key="pf_restore_uploader",
            )
            if uploaded_pf is not None:
                try:
                    restored = json.load(uploaded_pf)
                    if isinstance(restored, dict) and isinstance(restored.get("positions"), list):
                        if st.button("✅ 確認覆蓋還原帳本", key="btn_confirm_restore_pf"):
                            save_portfolio(
                                {
                                    "total_capital": float(restored.get("total_capital", 1_000_000.0)),
                                    "positions": restored["positions"],
                                }
                            )
                            st.success("持股帳本已還原成功！")
                            st.rerun()
                    else:
                        st.error("JSON 格式不正確（缺少 positions 陣列）。")
                except Exception as exc:
                    st.error(f"讀取備份檔失敗：{exc}")

with tab8:
    st.markdown("### ⏰ 自選股與持股批次掃描 ＋ 手機推播")
    st.caption(
        "整合今日盤前燈號、既有持股退場判定與自選股清單進場閘門；搭配專案根目錄的 `執行每日自動掃描.bat`，即可透過 Windows 工作排程器每日自動掃描並推播至手機。"
    )

    wl_col1, wl_col2 = st.columns([2, 1])
    with wl_col1:
        current_wl = load_watchlist()
        wl_text = st.text_area(
            "自選股追蹤清單（每行一個代碼，支援 2330、2330.TW、NVDA 等）",
            value="\n".join(current_wl),
            height=150,
            key="batch_wl_textarea",
        )
        if st.button("💾 儲存自選股清單", key="btn_save_wl"):
            raw_lines = [line.strip() for line in wl_text.splitlines() if line.strip()]
            saved_wl = save_watchlist(raw_lines)
            st.success(f"已更新並正規化 {len(saved_wl)} 檔自選股至 `data/watchlist.json`")

    with wl_col2:
        st.markdown("#### 📲 推播管道設定狀態")
        has_tg = bool(os.getenv("TELEGRAM_BOT_TOKEN") and os.getenv("TELEGRAM_CHAT_ID"))
        has_wb = bool(os.getenv("WEBHOOK_URL"))
        st.write(f"- **Telegram Bot**：{'✅ 已設定' if has_tg else '⚪ 未設定'}")
        st.write(f"- **Webhook ({os.getenv('WEBHOOK_CHANNEL', 'discord')})**：{'✅ 已設定' if has_wb else '⚪ 未設定'}")
        st.caption("請於 `.env` 中填入 `TELEGRAM_BOT_TOKEN`、`TELEGRAM_CHAT_ID` 或 `WEBHOOK_URL` 即可啟用自動推播。")

    st.divider()
    act_c1, act_c2 = st.columns(2)
    run_scan_only = act_c1.button("🚀 立即執行全盤批次掃描（不推播）", type="primary", use_container_width=True, key="btn_batch_dry")
    run_scan_notify = act_c2.button("📨 執行掃描並發送手機推播", use_container_width=True, key="btn_batch_notify")

    if run_scan_only or run_scan_notify:
        with st.spinner("正在掃描大盤燈號、全部持股與自選股清單..."):
            b_report, b_notify = run_daily_batch_scan(
                api_key=gemini_key, send_notify=run_scan_notify
            )
            st.session_state["batch_scan_result"] = (b_report, b_notify)

    batch_state = st.session_state.get("batch_scan_result")
    if batch_state is None:
        st.info("點擊上方按鈕即可執行全盤自動化掃描，一次掌握今日該買誰、該賣誰。")
    else:
        b_rep, b_noti = batch_state
        if run_scan_notify:
            if b_noti.get("sent"):
                st.success(f"已成功發送推播至：{', '.join(b_noti.get('channels', []))}")
            elif b_noti.get("errors"):
                st.error(f"推播失敗：{'; '.join(b_noti['errors'])}")
            else:
                st.warning("尚未設定任何 Telegram 或 Webhook 環境變數，因此未發送外部推播。")

        exp_b = b_rep.exposure
        bm1, bm2, bm3, bm4 = st.columns(4)
        bm1.metric("今日大盤燈號", b_rep.risk_light, f"風險分 {b_rep.risk_score:.1f}/100")
        bm2.metric("目前總持股水位", f"{exp_b.get('exposure_pct', 0):.1f}%", f"上限 {exp_b.get('max_exposure_pct', 85):.0f}%")
        bm3.metric("自選股放行進場", f"{len(b_rep.entry_candidates)} 檔")
        bm4.metric("自選股閘門攔截", f"{len(b_rep.entry_blocked)} 檔")

        st.markdown("#### 🚨 持股退場／減碼裁判明細")
        if b_rep.exit_alerts:
            st.dataframe(pd.DataFrame(b_rep.exit_alerts), use_container_width=True, hide_index=True)
        else:
            st.info("目前持股帳本為空。")

        st.markdown("#### ✅ 自選股放行進場名單")
        if b_rep.entry_candidates:
            st.dataframe(pd.DataFrame(b_rep.entry_candidates), use_container_width=True, hide_index=True)
        else:
            st.info("今日無通過 6 道進場閘門的自選股。")

        with st.expander(f"🚫 查看遭閘門攔截的自選股（共 {len(b_rep.entry_blocked)} 檔）"):
            if b_rep.entry_blocked:
                st.dataframe(pd.DataFrame(b_rep.entry_blocked), use_container_width=True, hide_index=True)

        with st.expander("📱 手機推播精簡戰報預覽（可直接複製）"):
            st.code(b_rep.markdown_summary, language="markdown")

with tab9:
    st.markdown("### 📒 實戰交易日誌與自動復盤統計")
    st.caption(
        "記錄每筆已結案交易並自動內扣台／美股交易成本，長期追蹤不同大盤燈號與是否遵守進場閘門下的實戰勝率，持續校準操盤紀律。"
    )

    review = compute_journal_review()
    jm1, jm2, jm3, jm4 = st.columns(4)
    jm1.metric("已結案交易數", f"{review['total_trades']} 筆")
    jm2.metric("實戰勝率", f"{review['win_rate_pct']:.1f}%")
    jm3.metric("累計淨損益", f"{review['total_pnl']:+,.0f}")
    jm4.metric("實戰獲利因子", f"{review['profit_factor']:.2f}")

    st.markdown("#### 💡 自動復盤診斷")
    for ins in review["insights"]:
        st.info(ins)

    with st.expander("➕ 登錄一筆已結案交易", expanded=review["total_trades"] == 0):
        j1, j2, j3, j4 = st.columns(4)
        j_sym = j1.text_input("股票代碼", value=bundle.symbol, key="jn_sym")
        j_shares = j2.number_input("交易股數", min_value=1, value=1000, step=100, key="jn_shares")
        j_entry = j3.number_input("進場價格", min_value=0.01, value=float(round(tech_res.latest_close, 2)), step=1.0, key="jn_entry")
        j_exit = j4.number_input("出場價格", min_value=0.01, value=float(round(tech_res.latest_close * 1.05, 2)), step=1.0, key="jn_exit")

        j5, j6, j7, j8 = st.columns(4)
        j_entry_date = j5.date_input("進場日期", value=date.today(), key="jn_edate")
        j_exit_date = j6.date_input("出場日期", value=date.today(), key="jn_xdate")
        j_mode = j7.selectbox("操作模式", options=["存股模式", "短線模式"], key="jn_mode")
        j_light = j8.selectbox("進場時大盤燈號", options=["綠燈", "黃燈", "紅燈"], key="jn_light")

        j_followed = st.checkbox("此筆進場有嚴格遵守「6 道統一進場閘門」", value=True, key="jn_followed")
        j_note = st.text_input("復盤心得與進出場檢討（選填）", key="jn_note")

        if st.button("💾 寫入交易日誌", type="primary", key="btn_log_trade"):
            if j_sym.strip():
                log_closed_trade(
                    symbol=j_sym,
                    shares=int(j_shares),
                    entry_price=float(j_entry),
                    exit_price=float(j_exit),
                    entry_date=j_entry_date.strftime("%Y-%m-%d"),
                    exit_date=j_exit_date.strftime("%Y-%m-%d"),
                    mode=j_mode,
                    risk_light=j_light,
                    followed_gate=bool(j_followed),
                    note=j_note,
                )
                st.success("已登錄交易並更新實戰復盤統計！")
                st.rerun()

    if review["total_trades"] > 0:
        g1, g2 = st.columns(2)
        with g1:
            st.markdown("#### 🚦 依大盤燈號分組統計")
            if review["by_risk_light"]:
                st.dataframe(pd.DataFrame(review["by_risk_light"]), use_container_width=True, hide_index=True)
        with g2:
            st.markdown("#### 🛡️ 依閘門紀律分組統計")
            if review["by_discipline"]:
                st.dataframe(pd.DataFrame(review["by_discipline"]), use_container_width=True, hide_index=True)

        st.divider()
        st.markdown("#### 📜 歷史交易明細")
        trades_rows = list_trades()
        st.dataframe(pd.DataFrame(trades_rows), use_container_width=True, hide_index=True)

        del_t1, del_t2 = st.columns([2, 1])
        with del_t1:
            del_id = st.selectbox(
                "選擇要刪除的交易編號 (id)",
                options=[r["id"] for r in trades_rows],
                format_func=lambda tid: next(
                    (f"#{r['id']} {r['代碼']} ({r['出場日']}, 損益 {r['淨損益']:+,.0f})" for r in trades_rows if r["id"] == tid),
                    str(tid),
                ),
                key="jn_del_id",
            )
        with del_t2:
            st.write("")
            st.write("")
            if st.button("🗑️ 刪除該筆紀錄", key="btn_del_trade"):
                delete_trade(int(del_id))
                st.success(f"已刪除交易 #{del_id}")
                st.rerun()

with tab_guide:
    st.markdown("### 🎓 新手看盤指南、線圖判讀與做空進退場全攻略")
    st.caption("專為從零開始或想建立交易紀律的投資人設計，手把手教您怎麼看這套系統並安全執行多空操作。")

    g_tab1, g_tab2, g_tab3, g_tab4 = st.tabs(
        [
            "🌱 新手如何觀察股票 (5 步驟 SOP)",
            "📈 線圖分析怎麼看",
            "🐻 為什麼可以做空 & 進退場教學",
            "⚡ 反攻點與搶反彈教學",
        ]
    )
    with g_tab1:
        st.markdown(BEGINNER_STOCK_GUIDE)
    with g_tab2:
        st.markdown(CHART_READING_GUIDE)
    with g_tab3:
        st.markdown(SHORT_SELLING_GUIDE)
    with g_tab4:
        st.markdown(REBOUND_TRADING_GUIDE)
