"""1~4 週最具上漲潛力股海選與手上持股換股建議引擎。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from src.backtest_engine import run_backtest
from src.event_guard import check_stock_upcoming_events
from src.guru_tracker import fetch_tw_institutional_flows
from src.market_data import fetch_stock_bundle, normalize_symbol
from src.news_analysis import fetch_and_analyze_news
from src.news_sentiment_monitor import run_daily_premarket_monitor
from src.technical import analyze_technicals
from src.trade_gate import evaluate_portfolio_exposure
from src.tw_strategy import calculate_position_sizing, evaluate_etf_rebalance


@dataclass
class StockOpportunity:
    """單一標的之未來 1~4 週多維度潛力評估結果。"""

    symbol: str
    name: str
    market: str
    latest_close: float
    potential_score: float  # 0 ~ 100
    rs_20d_vs_benchmark: float  # 近 20 日相對大盤超額報酬 (%)
    weinstein_stage: str
    tech_score: float
    news_score: float
    smart_money_note: str
    stop_loss: float
    target_price: float
    risk_reward_ratio: float
    has_upcoming_event: bool
    event_summary: str
    etf_status: str
    backtest_win_rate: Optional[float] = None
    highlights: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    action_tag: str = "⚖️ 中性觀望"


@dataclass
class ShortOpportunity:
    """單一標的之未來 1~4 週做空獲利潛力與防嘎空進退場計畫。"""

    symbol: str
    name: str
    market: str
    latest_close: float
    short_score: float  # 0 ~ 100
    rs_20d_vs_benchmark: float
    weinstein_stage: str
    rsi_14: float
    entry_strategy: str
    short_stop_loss: float
    short_stop_pct: float
    short_target_1: float
    short_target_2: float
    short_rr_ratio: float
    trailing_cover_rule: str
    smart_money_note: str
    has_upcoming_event: bool
    reasons: List[str] = field(default_factory=list)
    squeeze_warnings: List[str] = field(default_factory=list)
    short_tag: str = "⚖️ 中性觀望"


@dataclass
class SwapRecommendation:
    """針對手上單一持股的換股或續抱建議。"""

    holding_symbol: str
    holding_name: str
    holding_score: float
    holding_stage: str
    holding_pnl_pct: Optional[float]
    verdict: str  # "🔴 建議賣出轉現金" | "🔄 強烈建議換股" | "⚠️ 可考慮部分換股" | "🟢 建議續抱原股"
    target_symbol: str
    target_name: str
    target_score: float
    score_diff: float
    target_entry: float
    target_stop: float
    target_tp: float
    reason: str


@dataclass
class OpportunityScanResult:
    """1~4 週潛力海選與持股換股總體掃描結果。"""

    generated_at: str
    risk_light: str
    risk_score: float
    circuit_breaker_triggered: bool
    risk_action: str
    ranked_opportunities: List[StockOpportunity]
    holding_evaluations: List[StockOpportunity]
    swap_recommendations: List[SwapRecommendation]
    scanned_count: int
    failed_symbols: List[str] = field(default_factory=list)
    ranked_short_opportunities: List[ShortOpportunity] = field(default_factory=list)


def score_1_to_4w_opportunity(
    tech_score: float,
    weinstein_stage: str,
    rs_20d: float,
    smart_money_score: float,
    news_score: float,
    risk_reward_ratio: float,
    has_upcoming_event: bool = False,
    etf_status: str = "",
) -> Tuple[float, List[str], List[str], str]:
    """結合技術、溫斯坦階段、RS 相對強弱、籌碼、消息、盈虧比與避雷計算 1~4 週潛力分 (0~100)。"""
    highlights: List[str] = []
    warnings: List[str] = []

    base = float(tech_score) * 0.45 + 22.0

    # 1. 溫斯坦階段循環
    if "第二階段" in weinstein_stage:
        stage_adj = 12.0
        highlights.append("處於溫斯坦第二階段（上升推升期）")
    elif "第一階段" in weinstein_stage:
        stage_adj = 3.0
        highlights.append("處於第一階段築底末期")
    elif "第四階段" in weinstein_stage:
        stage_adj = -25.0
        warnings.append("處於第四階段下跌期，均線壓制破底風險高")
    else:
        stage_adj = -10.0
        warnings.append("處於第三階段高檔洗盤／過渡期，波動較大")

    # 2. 20 日相對大盤強弱 (RS)
    if rs_20d >= 8.0:
        rs_adj = 12.0
        highlights.append(f"近 20 日大幅領先大盤 {rs_20d:+.1f}%")
    elif rs_20d >= 3.0:
        rs_adj = 7.0
        highlights.append(f"近 20 日強於大盤 {rs_20d:+.1f}%")
    elif rs_20d >= 0.0:
        rs_adj = 2.0
    elif rs_20d <= -5.0:
        rs_adj = -10.0
        warnings.append(f"近 20 日顯著弱於大盤 ({rs_20d:+.1f}%)")
    else:
        rs_adj = -4.0

    # 3. 聰明錢籌碼動能 (-10 ~ +12)
    sm_adj = max(-10.0, min(12.0, float(smart_money_score)))
    if sm_adj >= 6.0:
        highlights.append("法人／量價呈現積極吸籌")
    elif sm_adj <= -6.0:
        warnings.append("近期法人／量價動能偏空流出")

    # 4. 消息面情緒 (以 50 為中軸，影響 ±12.5)
    news_adj = (float(news_score) - 50.0) * 0.25
    if news_score >= 65.0:
        highlights.append(f"消息面偏多（{news_score:.0f}/100）")
    elif news_score <= 38.0:
        warnings.append(f"近期消息面偏空（{news_score:.0f}/100）")

    # 5. 盈虧比
    if risk_reward_ratio >= 3.0:
        rr_adj = 6.0
        highlights.append(f"風險報酬比佳（{risk_reward_ratio:.2f}:1）")
    elif risk_reward_ratio >= 2.0:
        rr_adj = 3.0
    elif risk_reward_ratio < 1.5:
        rr_adj = -6.0
        warnings.append(f"短線盈虧比偏低（{risk_reward_ratio:.2f}:1）")
    else:
        rr_adj = 0.0

    # 6. 避雷與 ETF 季調扣分
    guard_adj = 0.0
    if has_upcoming_event:
        guard_adj -= 12.0
        warnings.append("未來 3 天內有財報／法說／除權息事件")
    if "倒貨風險" in etf_status or "剔除踩踏" in etf_status:
        guard_adj -= 15.0
        warnings.append(f"ETF 季調警戒：{etf_status}")

    raw_score = base + stage_adj + rs_adj + sm_adj + news_adj + rr_adj + guard_adj
    final_score = round(max(0.0, min(100.0, raw_score)), 1)

    if "第四階段" in weinstein_stage or final_score < 45.0:
        action_tag = "⚠️ 轉弱避開"
    elif has_upcoming_event or "倒貨風險" in etf_status or "剔除踩踏" in etf_status:
        action_tag = "⏳ 事件避雷觀察"
    elif final_score >= 68.0 and "第二階段" in weinstein_stage:
        action_tag = "🔥 優先候選"
    elif final_score >= 58.0:
        action_tag = "👀 觀察名單"
    else:
        action_tag = "⚖️ 中性觀望"

    return final_score, highlights, warnings, action_tag


def score_1_to_4w_short_opportunity(
    tech_score: float,
    weinstein_stage: str,
    rs_20d: float,
    smart_money_score: float,
    news_score: float,
    rsi_14: float,
    has_upcoming_event: bool = False,
    etf_status: str = "",
) -> Tuple[float, List[str], List[str], str]:
    """結合技術弱勢、第四階段、相對大盤弱勢、籌碼賣壓與防嘎空條件計算 1~4 週做空分數 (0~100)。"""
    reasons: List[str] = []
    squeeze_warnings: List[str] = []

    base = (100.0 - float(tech_score)) * 0.45 + 15.0

    # 1. 溫斯坦階段循環（做空核心）
    if "第四階段" in weinstein_stage:
        stage_adj = 20.0
        reasons.append("處於溫斯坦第四階段（空頭下跌期），均線下彎壓制")
    elif "第三階段" in weinstein_stage:
        stage_adj = 8.0
        reasons.append("處於第三階段做頭／高檔洗盤期，動能轉弱")
    elif "第一階段" in weinstein_stage:
        stage_adj = -10.0
        squeeze_warnings.append("處於第一階段築底期，下檔空間有限且易反彈")
    else:
        stage_adj = -28.0
        squeeze_warnings.append("處於第二階段多頭上升期，逆勢放空極易遭嘎空")

    # 2. 20 日相對大盤弱勢 (RS)
    if rs_20d <= -8.0:
        rs_adj = 12.0
        reasons.append(f"近 20 日顯著弱於大盤 ({rs_20d:+.1f}%)，資金撤離明顯")
    elif rs_20d <= -3.0:
        rs_adj = 7.0
        reasons.append(f"近 20 日落後大盤 ({rs_20d:+.1f}%)")
    elif rs_20d >= 3.0:
        rs_adj = -12.0
        squeeze_warnings.append(f"近 20 日強於大盤 ({rs_20d:+.1f}%)，不可逆勢空強勢股")
    else:
        rs_adj = 0.0

    # 3. 聰明錢籌碼賣壓
    if smart_money_score <= -6.0:
        sm_adj = 10.0
        reasons.append("法人／量價呈現積極流出賣超")
    elif smart_money_score <= -3.0:
        sm_adj = 5.0
        reasons.append("近期法人／量價動能偏弱調節")
    elif smart_money_score >= 6.0:
        sm_adj = -10.0
        squeeze_warnings.append("法人／量價積極吸籌，放空易遇買盤護盤")
    else:
        sm_adj = 0.0

    # 4. 消息面偏空加成
    news_adj = (50.0 - float(news_score)) * 0.25
    if news_score <= 40.0:
        reasons.append(f"消息面偏空（{news_score:.0f}/100）")
    elif news_score >= 65.0:
        squeeze_warnings.append(f"近期消息面偏多（{news_score:.0f}/100），慎防利多嘎空")

    # 5. ETF 被動賣壓加成
    etf_adj = 0.0
    if "剔除踩踏" in etf_status:
        etf_adj = 10.0
        reasons.append("面臨高股息 ETF 剔除被動賣壓")
    elif "倒貨風險" in etf_status:
        etf_adj = 6.0
        reasons.append("處於 ETF 季調生效前夕主力倒貨風險期")

    # 6. 防嘎空與過跌保護
    guard_adj = 0.0
    if rsi_14 <= 25.0:
        guard_adj -= 12.0
        squeeze_warnings.append(f"RSI 僅 {rsi_14:.1f}（≤25 嚴重超賣），勿追空地板，應等反彈無力再空")
    if has_upcoming_event:
        guard_adj -= 15.0
        squeeze_warnings.append("未來 3 天內有除權息／財報事件，慎防強制回補與跳空嘎空")

    raw_score = base + stage_adj + rs_adj + sm_adj + news_adj + etf_adj + guard_adj
    final_score = round(max(0.0, min(100.0, raw_score)), 1)

    if "第二階段" in weinstein_stage or final_score < 45.0:
        short_tag = "🚫 不適合做空"
    elif has_upcoming_event or rsi_14 <= 25.0:
        short_tag = "⏳ 謹防嘎空／待反彈"
    elif final_score >= 68.0 and ("第四階段" in weinstein_stage or "第三階段" in weinstein_stage):
        short_tag = "🐻 優先放空候選"
    elif final_score >= 58.0:
        short_tag = "👀 空方觀察名單"
    else:
        short_tag = "⚖️ 中性觀望"

    return final_score, reasons, squeeze_warnings, short_tag


def _compute_20d_return(df: pd.DataFrame) -> Optional[float]:
    """計算近 20 個交易日累積漲跌幅 (%)。"""
    if df is None or df.empty or len(df) < 2:
        return None
    closes = df["Close"].dropna()
    if len(closes) < 2:
        return None
    lookback = min(20, len(closes) - 1)
    prev = float(closes.iloc[-1 - lookback])
    curr = float(closes.iloc[-1])
    if prev <= 0:
        return None
    return round((curr / prev - 1.0) * 100.0, 2)


def _fetch_benchmark_20d_returns() -> Dict[str, float]:
    """抓取台股 ^TWII 與美股 ^GSPC 近 20 日報酬作為 RS 強弱基準。"""
    benchmarks: Dict[str, float] = {"TW": 0.0, "US": 0.0}
    for mkt, sym in (("TW", "^TWII"), ("US", "^GSPC")):
        try:
            b = fetch_stock_bundle(sym, period="3mo")
            if b is not None:
                ret = _compute_20d_return(b.history)
                if ret is not None:
                    benchmarks[mkt] = ret
        except Exception:
            pass
    return benchmarks


def _evaluate_single_symbol(
    symbol: str,
    benchmark_returns: Dict[str, float],
    include_backtest: bool = False,
) -> Optional[Tuple[StockOpportunity, ShortOpportunity]]:
    """擷取並計算單一標的之 1~4 週多空波段潛力指標。"""
    bundle = fetch_stock_bundle(symbol, period="1y")
    if bundle is None or bundle.history.empty:
        return None

    tech = analyze_technicals(bundle.history)
    news = fetch_and_analyze_news(
        bundle.symbol, bundle.info.get("name", bundle.symbol), bundle.market
    )
    pos_plan = calculate_position_sizing(tech, total_capital=1_000_000.0, risk_pct=1.5)

    stock_20d = _compute_20d_return(bundle.history)
    bench_20d = benchmark_returns.get(bundle.market, 0.0)
    rs_20d = round((stock_20d - bench_20d), 2) if stock_20d is not None else 0.0

    etf_status = ""
    smart_score = 0.0
    smart_note = "無特殊法人籌碼資料"

    if bundle.market == "TW":
        flows = fetch_tw_institutional_flows(bundle.symbol, days=20)
        etf_status, _, _ = evaluate_etf_rebalance(tech, flows)
        if flows and not flows.get("error"):
            s = flows.get("summary", {})
            foreign = int(s.get("外資合計(張)", 0))
            trust = int(s.get("投信合計(張)", 0))
            net = foreign + trust
            if trust > 0 and foreign > 0:
                smart_score = 11.0
                smart_note = f"近 20 日外資與投信同步買超 {net:,} 張"
            elif trust > 0:
                smart_score = 7.0
                smart_note = f"近 20 日投信買超 {trust:,} 張（外資 {foreign:+,} 張）"
            elif net > 0:
                smart_score = 4.0
                smart_note = f"近 20 日外資與投信合計買超 {net:,} 張"
            elif net < -1000:
                smart_score = -8.0
                smart_note = f"近 20 日外資與投信合計賣超 {abs(net):,} 張"
            else:
                smart_score = -3.0
                smart_note = f"近 20 日法人小幅調節 ({net:+,} 張)"
    else:
        # 美股以量價攻擊比作為短線吸籌指標
        vol_ratio = float(tech.df["Vol_Ratio"].iloc[-1])
        prev_c = float(tech.df["Close"].iloc[-2]) if len(tech.df) >= 2 else tech.latest_close
        if vol_ratio >= 1.3 and tech.latest_close > prev_c:
            smart_score = 8.0
            smart_note = f"放量收紅（20 日均量 {vol_ratio:.1f} 倍）"
        elif vol_ratio >= 1.3 and tech.latest_close < prev_c:
            smart_score = -7.0
            smart_note = f"放量走弱（20 日均量 {vol_ratio:.1f} 倍）"
        else:
            smart_note = f"量能溫和（20 日均量 {vol_ratio:.1f} 倍）"

    ev_info = check_stock_upcoming_events(bundle.symbol, days_ahead=3)
    score, highlights, warnings, action_tag = score_1_to_4w_opportunity(
        tech_score=tech.score,
        weinstein_stage=tech.weinstein_stage,
        rs_20d=rs_20d,
        smart_money_score=smart_score,
        news_score=news.overall_score,
        risk_reward_ratio=pos_plan.risk_reward_ratio,
        has_upcoming_event=ev_info["has_upcoming_event"],
        etf_status=etf_status,
    )

    bt_wr: Optional[float] = None
    if include_backtest and len(bundle.history) >= 30:
        try:
            bt = run_backtest(
                bundle.history,
                strategy_name="均線突破 2:1 盈虧比策略",
                initial_capital=1_000_000.0,
                market=bundle.market,
            )
            if bt.total_trades > 0:
                bt_wr = bt.win_rate_pct
        except Exception:
            bt_wr = None

    long_op = StockOpportunity(
        symbol=bundle.symbol,
        name=str(bundle.info.get("name", bundle.symbol)),
        market=bundle.market,
        latest_close=round(tech.latest_close, 2),
        potential_score=score,
        rs_20d_vs_benchmark=rs_20d,
        weinstein_stage=tech.weinstein_stage,
        tech_score=tech.score,
        news_score=news.overall_score,
        smart_money_note=smart_note,
        stop_loss=pos_plan.stop_loss_price,
        target_price=pos_plan.target_price_1,
        risk_reward_ratio=pos_plan.risk_reward_ratio,
        has_upcoming_event=ev_info["has_upcoming_event"],
        event_summary=ev_info["summary"],
        etf_status=etf_status,
        backtest_win_rate=bt_wr,
        highlights=highlights,
        warnings=warnings,
        action_tag=action_tag,
    )

    last_row = tech.df.iloc[-1]
    rsi_14 = float(last_row["RSI_14"])
    sma10 = float(last_row["SMA_10"])
    sma20 = float(last_row["SMA_20"])
    atr = tech.atr_14 if tech.atr_14 > 0 else tech.latest_close * 0.02

    short_score, short_reasons, squeeze_warns, short_tag = score_1_to_4w_short_opportunity(
        tech_score=tech.score,
        weinstein_stage=tech.weinstein_stage,
        rs_20d=rs_20d,
        smart_money_score=smart_score,
        news_score=news.overall_score,
        rsi_14=rsi_14,
        has_upcoming_event=ev_info["has_upcoming_event"],
        etf_status=etf_status,
    )

    if rsi_14 <= 28.0:
        entry_strat = f"短線過跌 (RSI {rsi_14:.1f})，等反彈測試 10MA ({sma10:,.2f}) 無力再放空"
    else:
        entry_strat = f"反彈遇 20MA ({sma20:,.2f}) 反壓不過，或跌破前低 ({tech.key_swing_low:,.2f}) 放空"

    if tech.resistance_20d > tech.latest_close:
        raw_short_stop = max(
            tech.latest_close * 1.03,
            min(tech.resistance_20d * 1.01, tech.latest_close + 2.0 * atr),
        )
    else:
        raw_short_stop = max(tech.latest_close * 1.03, tech.latest_close + 2.0 * atr)
    short_stop = round(raw_short_stop, 2)
    short_risk = max(0.01, short_stop - tech.latest_close)
    short_stop_pct = round(short_risk / tech.latest_close * 100.0, 2) if tech.latest_close > 0 else 0.0
    short_t1 = max(0.01, round(tech.latest_close - 2.0 * short_risk, 2))
    short_t2 = max(0.01, round(tech.latest_close - 3.0 * short_risk, 2))
    short_rr = round((tech.latest_close - short_t1) / short_risk, 2)

    short_op = ShortOpportunity(
        symbol=bundle.symbol,
        name=str(bundle.info.get("name", bundle.symbol)),
        market=bundle.market,
        latest_close=round(tech.latest_close, 2),
        short_score=short_score,
        rs_20d_vs_benchmark=rs_20d,
        weinstein_stage=tech.weinstein_stage,
        rsi_14=round(rsi_14, 1),
        entry_strategy=entry_strat,
        short_stop_loss=short_stop,
        short_stop_pct=short_stop_pct,
        short_target_1=short_t1,
        short_target_2=short_t2,
        short_rr_ratio=short_rr,
        trailing_cover_rule=f"收盤站回 10MA ({sma10:,.2f}) 或爆量留長下影線時移動回補",
        smart_money_note=smart_note,
        has_upcoming_event=ev_info["has_upcoming_event"],
        reasons=short_reasons,
        squeeze_warnings=squeeze_warns,
        short_tag=short_tag,
    )
    return long_op, short_op


def generate_swap_recommendations(
    holdings_eval: List[StockOpportunity],
    holding_meta_map: Dict[str, Dict[str, Any]],
    candidates: List[StockOpportunity],
    risk_light: str = "綠燈",
    is_over_exposed: bool = False,
) -> List[SwapRecommendation]:
    """比對目前持股與市場強勢候選股，產出汰弱留強或轉現金防禦建議。"""
    holding_syms = {h.symbol.upper() for h in holdings_eval}
    eligible_targets = [
        c
        for c in candidates
        if c.symbol.upper() not in holding_syms
        and "第四階段" not in c.weinstein_stage
        and not c.has_upcoming_event
        and "倒貨風險" not in c.etf_status
        and "剔除踩踏" not in c.etf_status
        and c.potential_score >= 62.0
    ]
    eligible_targets.sort(key=lambda x: x.potential_score, reverse=True)
    best_target = eligible_targets[0] if eligible_targets else None

    recommendations: List[SwapRecommendation] = []
    for h in holdings_eval:
        meta = holding_meta_map.get(h.symbol.upper(), {})
        avg_cost = float(meta.get("avg_cost") or 0.0)
        pnl_pct = (
            round((h.latest_close / avg_cost - 1.0) * 100.0, 2)
            if avg_cost > 0
            else None
        )

        # 1. 大盤紅燈防禦優先：弱勢股或超標倉位先賣出轉現金
        if risk_light == "紅燈" and (
            "第四階段" in h.weinstein_stage or h.potential_score < 50.0 or is_over_exposed
        ):
            recommendations.append(
                SwapRecommendation(
                    holding_symbol=h.symbol,
                    holding_name=h.name,
                    holding_score=h.potential_score,
                    holding_stage=h.weinstein_stage,
                    holding_pnl_pct=pnl_pct,
                    verdict="🔴 建議賣出轉現金",
                    target_symbol="現金部位",
                    target_name="防禦降倉",
                    target_score=0.0,
                    score_diff=0.0,
                    target_entry=0.0,
                    target_stop=0.0,
                    target_tp=0.0,
                    reason=(
                        f"目前大盤為紅燈且該股評分僅 {h.potential_score:.1f}（{h.weinstein_stage}），"
                        "建議先減碼轉現金將總水位壓至 30% 以下，不急著換股追價。"
                    ),
                )
            )
            continue

        if best_target is None:
            recommendations.append(
                SwapRecommendation(
                    holding_symbol=h.symbol,
                    holding_name=h.name,
                    holding_score=h.potential_score,
                    holding_stage=h.weinstein_stage,
                    holding_pnl_pct=pnl_pct,
                    verdict="🟢 建議續抱原股",
                    target_symbol="-",
                    target_name="暫無更優合格替代股",
                    target_score=0.0,
                    score_diff=0.0,
                    target_entry=0.0,
                    target_stop=0.0,
                    target_tp=0.0,
                    reason="候選池中尚無同時滿足非第四階段、無避雷且潛力分 ≥ 62 的更優替代標的。",
                )
            )
            continue

        diff = round(best_target.potential_score - h.potential_score, 1)

        # 2. 強烈建議換股：分差顯著 (≥ 18) 且目標夠強 (≥ 68) 且非紅燈
        if diff >= 18.0 and best_target.potential_score >= 68.0 and risk_light != "紅燈":
            recommendations.append(
                SwapRecommendation(
                    holding_symbol=h.symbol,
                    holding_name=h.name,
                    holding_score=h.potential_score,
                    holding_stage=h.weinstein_stage,
                    holding_pnl_pct=pnl_pct,
                    verdict="🔄 強烈建議換股",
                    target_symbol=best_target.symbol,
                    target_name=best_target.name,
                    target_score=best_target.potential_score,
                    score_diff=diff,
                    target_entry=best_target.latest_close,
                    target_stop=best_target.stop_loss,
                    target_tp=best_target.target_price,
                    reason=(
                        f"{best_target.symbol} 1~4 週潛力分達 {best_target.potential_score:.1f}，領先原持股 "
                        f"+{diff:.1f} 分（足夠覆蓋雙邊交易手續費與證交稅），且處於{best_target.weinstein_stage}。"
                    ),
                )
            )
        # 3. 可考慮部分換股：綠燈且分差 12~18 分且目標處於第二階段
        elif (
            12.0 <= diff < 18.0
            and best_target.potential_score >= 65.0
            and "第二階段" in best_target.weinstein_stage
            and risk_light == "綠燈"
        ):
            recommendations.append(
                SwapRecommendation(
                    holding_symbol=h.symbol,
                    holding_name=h.name,
                    holding_score=h.potential_score,
                    holding_stage=h.weinstein_stage,
                    holding_pnl_pct=pnl_pct,
                    verdict="⚠️ 可考慮部分換股",
                    target_symbol=best_target.symbol,
                    target_name=best_target.name,
                    target_score=best_target.potential_score,
                    score_diff=diff,
                    target_entry=best_target.latest_close,
                    target_stop=best_target.stop_loss,
                    target_tp=best_target.target_price,
                    reason=(
                        f"{best_target.symbol} 領先原持股 +{diff:.1f} 分且屬第二階段強勢股，可考慮先將原持股換倉 50% 汰弱留強。"
                    ),
                )
            )
        # 4. 建議續抱原股
        else:
            recommendations.append(
                SwapRecommendation(
                    holding_symbol=h.symbol,
                    holding_name=h.name,
                    holding_score=h.potential_score,
                    holding_stage=h.weinstein_stage,
                    holding_pnl_pct=pnl_pct,
                    verdict="🟢 建議續抱原股",
                    target_symbol=best_target.symbol,
                    target_name=best_target.name,
                    target_score=best_target.potential_score,
                    score_diff=diff,
                    target_entry=best_target.latest_close,
                    target_stop=best_target.stop_loss,
                    target_tp=best_target.target_price,
                    reason=(
                        f"原持股評分 {h.potential_score:.1f} 分表現穩健（與最強候選 {best_target.symbol} 分差 {diff:+.1f} 分），"
                        "差距未達換股成本門檻或大盤燈號不建議換倉。"
                    ),
                )
            )

    return recommendations


def run_opportunity_and_swap_scan(
    universe_symbols: List[str],
    holdings: List[Dict[str, Any]],
    total_capital: float = 1_000_000.0,
    api_key: str = "",
    include_premarket_light: bool = True,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> OpportunityScanResult:
    """一鍵掃描候選池與手上持股，產出 1~4 週潛力排行與換股建議。"""
    if include_premarket_light:
        pm = run_daily_premarket_monitor(api_key=api_key)
        risk_light = pm.risk_light
        risk_score = pm.risk_score
        cb = pm.circuit_breaker_triggered
        risk_action = pm.risk_action
    else:
        risk_light = "綠燈"
        risk_score = 30.0
        cb = False
        risk_action = "正常觀察：維持既有策略與倉位上限"

    # 正規化並去重合併「候選池 ∪ 既有持股」
    holding_meta_map: Dict[str, Dict[str, Any]] = {}
    holding_syms: List[str] = []
    for pos in holdings:
        raw_s = str(pos.get("symbol", "")).strip()
        if not raw_s:
            continue
        cands = normalize_symbol(raw_s)
        canon = cands[0] if cands else raw_s.upper()
        holding_meta_map[canon.upper()] = pos
        if canon.upper() not in {s.upper() for s in holding_syms}:
            holding_syms.append(canon)

    all_symbols: List[str] = []
    seen = set()
    for raw_s in list(universe_symbols) + holding_syms:
        text = str(raw_s).strip()
        if not text:
            continue
        cands = normalize_symbol(text)
        canon = cands[0] if cands else text.upper()
        if canon.upper() not in seen:
            seen.add(canon.upper())
            all_symbols.append(canon)

    benchmark_returns = _fetch_benchmark_20d_returns()

    eval_map: Dict[str, StockOpportunity] = {}
    short_map: Dict[str, ShortOpportunity] = {}
    failed_symbols: List[str] = []
    total_tasks = len(all_symbols)
    completed = 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        future_to_sym = {
            executor.submit(_evaluate_single_symbol, sym, benchmark_returns, False): sym
            for sym in all_symbols
        }
        for future in as_completed(future_to_sym):
            sym = future_to_sym[future]
            completed += 1
            if progress_callback is not None:
                progress_callback(completed, total_tasks, sym)
            try:
                res = future.result()
                if res is not None:
                    long_op, short_op = res
                    eval_map[long_op.symbol.upper()] = long_op
                    eval_map[sym.upper()] = long_op
                    short_map[short_op.symbol.upper()] = short_op
                    short_map[sym.upper()] = short_op
                else:
                    failed_symbols.append(sym)
            except Exception:
                failed_symbols.append(sym)

    # 整理候選池排序（去重後取前 8 名補算 1 年策略回測勝率）
    unique_evals: Dict[str, StockOpportunity] = {}
    for op in eval_map.values():
        unique_evals[op.symbol.upper()] = op

    unique_shorts: Dict[str, ShortOpportunity] = {}
    for sop in short_map.values():
        unique_shorts[sop.symbol.upper()] = sop

    ranked_all = sorted(
        unique_evals.values(), key=lambda x: x.potential_score, reverse=True
    )
    ranked_short_all = sorted(
        unique_shorts.values(), key=lambda x: x.short_score, reverse=True
    )
    for top_op in ranked_all[:8]:
        try:
            b = fetch_stock_bundle(top_op.symbol, period="1y")
            if b is not None and len(b.history) >= 30:
                bt = run_backtest(
                    b.history,
                    strategy_name="均線突破 2:1 盈虧比策略",
                    initial_capital=1_000_000.0,
                    market=b.market,
                )
                if bt.total_trades > 0:
                    top_op.backtest_win_rate = bt.win_rate_pct
        except Exception:
            pass

    holding_evals: List[StockOpportunity] = []
    latest_prices: Dict[str, float] = {}
    for h_sym in holding_syms:
        op = eval_map.get(h_sym.upper())
        if op is not None:
            holding_evals.append(op)
            latest_prices[h_sym.upper()] = op.latest_close

    exposure = evaluate_portfolio_exposure(
        holdings, latest_prices, total_capital, risk_light
    )
    swap_recs = generate_swap_recommendations(
        holdings_eval=holding_evals,
        holding_meta_map=holding_meta_map,
        candidates=ranked_all,
        risk_light=risk_light,
        is_over_exposed=exposure["is_over_exposed"],
    )

    return OpportunityScanResult(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        risk_light=risk_light,
        risk_score=risk_score,
        circuit_breaker_triggered=cb,
        risk_action=risk_action,
        ranked_opportunities=ranked_all,
        holding_evaluations=holding_evals,
        swap_recommendations=swap_recs,
        scanned_count=len(unique_evals),
        failed_symbols=failed_symbols,
        ranked_short_opportunities=ranked_short_all,
    )


def generate_ai_swap_brief(scan_res: OpportunityScanResult, api_key: str = "") -> str:
    """請 Gemini AI 針對 Top 5 潛力股與換股建議生成 1~4 週操作簡報（無 Key 回傳規則摘要）。"""
    effective_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    top5_lines = "\n".join(
        f"- {op.symbol} ({op.name}): 潛力分 {op.potential_score}, 標籤 {op.action_tag}, "
        f"20日相對大盤 {op.rs_20d_vs_benchmark:+.1f}%, {op.weinstein_stage}, "
        f"現價 {op.latest_close}, 停損 {op.stop_loss}, 目標 {op.target_price}, 籌碼:{op.smart_money_note}"
        for op in scan_res.ranked_opportunities[:5]
    ) or "- 無"

    swap_lines = "\n".join(
        f"- {s.holding_symbol} ({s.holding_score}分) ➔ {s.verdict} (目標:{s.target_symbol} {s.target_score}分)｜{s.reason}"
        for s in scan_res.swap_recommendations
    ) or "- 目前無登錄持股"

    if not effective_key:
        return f"""### 📐 1~4 週波段與換股量化行動摘要（未啟用 Gemini AI）
- **大盤環境**：{scan_res.risk_light}（風險分 {scan_res.risk_score:.1f}/100）— {scan_res.risk_action}
- **Top 5 潛力觀察標的**：
{top5_lines}
- **手上持股換股結論**：
{swap_lines}

> 💡 填入 `GEMINI_API_KEY` 後可由 AI 為您彙整進場節奏與汰弱留強的執行優先順序。
"""

    prompt = f"""你是專業的台美股波段操盤手，請依據下方系統量化掃描結果，用**繁體中文**給出精簡、可執行的「未來 1~4 週選股與換股行動計畫」（請嚴格遵守大盤燈號紀律，紅燈時不可鼓勵追價買進）。

【大盤風險環境】
- 燈號：{scan_res.risk_light}（總分 {scan_res.risk_score:.1f}/100，熔斷={scan_res.circuit_breaker_triggered}）
- 行動原則：{scan_res.risk_action}

【1~4 週潛力排行 Top 5】
{top5_lines}

【手上持股換股診斷】
{swap_lines}

請依下列三點條列輸出：
1. **本週倉位總體戰略**（依據紅/黃/綠燈決定該攻還是該守）
2. **手上持股處理優先順序**（明確指出誰該賣/換、誰該抱）
3. **1~4 週首選觀察名單與進場條件**（待大盤與回測支撐確認後的觀察價格區間）
"""
    try:
        from google import genai

        client = genai.Client(api_key=effective_key)
        for model_name in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
            try:
                resp = client.models.generate_content(model=model_name, contents=prompt)
                text = getattr(resp, "text", "") or ""
                if text.strip():
                    return text.strip()
            except Exception as exc:
                err_txt = str(exc)
                if not any(c in err_txt for c in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "404")):
                    raise
    except Exception:
        pass

    return f"""### 📐 1~4 週波段與換股量化行動摘要（AI 暫時無法連線，已切換規則摘要）
- **大盤環境**：{scan_res.risk_light}（風險分 {scan_res.risk_score:.1f}/100）
- **Top 5 潛力標的**：
{top5_lines}
- **手上持股換股結論**：
{swap_lines}
"""
