"""台股專業量化操盤引擎：大盤位階、溫斯坦四階段、ETF 季調、五維度評分(-10~+10)與部位控管。"""

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

import yfinance as yf

from src.cache import cache
from src.technical import TechnicalResult


ETF_REBALANCE_MONTHS = {3, 5, 6, 9, 11, 12}


@dataclass
class TwMarketContext:
    """台股加權指數 (^TWII) 系統性風險背景。"""

    index_close: float
    index_ma20: float
    above_ma20: bool
    change_pct: float
    risk_score: float  # -10 ~ +10
    status_label: str
    data_date: str


@dataclass
class PositionSizingPlan:
    """單筆固定風險法與金字塔建倉試算結果。"""

    total_capital: float
    risk_pct: float
    max_loss_amount: float
    entry_price: float
    stop_loss_price: float
    stop_loss_pct: float
    target_price_1: float
    target_price_2: float
    risk_reward_ratio: float
    meets_rr_rule: bool
    suggested_shares: int
    suggested_lots: float
    pyramid_probe_shares: int
    pyramid_add_shares: int
    pyramid_chase_shares: int


@dataclass
class TwQuantAssessment:
    """台股五維度綜合量化評估結果。"""

    mode: str  # "存股模式" | "短線模式"
    total_score: float  # -10.0 ~ +10.0
    score_label: str
    action_recommendation: str
    dimension_scores: List[Dict[str, Any]]
    market_ctx: TwMarketContext
    etf_status: str
    etf_dtc_days: Optional[float]
    etf_note: str
    position_plan: PositionSizingPlan
    trailing_exit_rule: str
    data_date: str


def fetch_tw_market_context() -> TwMarketContext:
    """抓取加權指數 (^TWII) 判斷台股大盤位階與系統性風險。"""
    cache_key = "tw_market_ctx:TWII"
    cached = cache.get(cache_key)
    if cached is not None:
        return TwMarketContext(**cached)

    try:
        hist = yf.Ticker("^TWII").history(period="3mo", interval="1d", auto_adjust=True)
        if hist.empty or len(hist) < 2:
            raise ValueError("無法取得 ^TWII 資料")
        close_s = hist["Close"].dropna()
        idx_close = float(close_s.iloc[-1])
        prev_close = float(close_s.iloc[-2])
        ma20 = float(close_s.rolling(20, min_periods=1).mean().iloc[-1])
        chg_pct = ((idx_close - prev_close) / prev_close * 100.0) if prev_close else 0.0
        above_ma20 = idx_close >= ma20
        data_date = close_s.index[-1].strftime("%Y-%m-%d")

        if above_ma20 and chg_pct > -1.5:
            risk_score = 6.0 if idx_close > ma20 * 1.015 else 3.0
            label = "大盤站穩月線 (20MA)，系統性風險可控"
        elif not above_ma20 and chg_pct <= -1.5:
            risk_score = -8.0
            label = "大盤跌破月線且急殺，強制警戒空頭系統風險"
        else:
            risk_score = -3.0
            label = "大盤位於月線 (20MA) 之下整理，操作宜降低槓桿"

        ctx = TwMarketContext(
            index_close=round(idx_close, 2),
            index_ma20=round(ma20, 2),
            above_ma20=above_ma20,
            change_pct=round(chg_pct, 2),
            risk_score=risk_score,
            status_label=label,
            data_date=data_date,
        )
        cache.set(cache_key, ctx.__dict__, ttl_seconds=900)
        return ctx
    except Exception:
        return TwMarketContext(
            index_close=0.0,
            index_ma20=0.0,
            above_ma20=True,
            change_pct=0.0,
            risk_score=0.0,
            status_label="大盤指數資料暫時無法取得（以中性 0 分計）",
            data_date="查無",
        )


def evaluate_etf_rebalance(
    tech: TechnicalResult, tw_flows: Optional[Dict], now: Optional[datetime] = None
) -> tuple[str, Optional[float], str]:
    """評估高股息 ETF 季調月份與投信被動胃納天數 (DTC)。"""
    dt = now or datetime.now()
    in_rebalance_month = dt.month in ETF_REBALANCE_MONTHS
    vol_ma20_lots = max(1.0, float(tech.df["Vol_MA20"].iloc[-1]) / 1000.0)

    trust_net_lots = 0
    if tw_flows and not tw_flows.get("error"):
        trust_net_lots = int(tw_flows.get("summary", {}).get("投信合計(張)", 0))

    dtc = round(abs(trust_net_lots) / vol_ma20_lots, 2) if vol_ma20_lots > 0 else 0.0

    if not in_rebalance_month:
        return (
            "非高股息 ETF 主要換股月",
            dtc,
            f"本月（{dt.month}月）非傳統高股息 ETF 集中季調生效月；近 20 日投信淨動向 {trust_net_lots:+,} 張（約佔均量 {dtc:.1f} 天）。",
        )

    if trust_net_lots > 0 and dtc >= 3.0:
        if dt.day >= 15:
            return (
                "疑似被動推升 / 倒貨風險期",
                dtc,
                f"本月為 ETF 季調月份，投信近 20 日買超 {trust_net_lots:,} 張（估算胃納 {dtc:.1f} 天 ≥ 3 天）。接近生效期嚴禁追高，留意最後一盤爆量倒貨風險。",
            )
        return (
            "潛在提前卡位 / 被動買盤期",
            dtc,
            f"本月為 ETF 季調月份，投信買超 {trust_net_lots:,} 張（估算胃納 {dtc:.1f} 天 ≥ 3 天），若處第二階段回測守穩具籌碼支撐。",
        )

    if trust_net_lots < 0 and dtc >= 3.0:
        return (
            "潛在剔除踩踏警戒期",
            dtc,
            f"本月為 ETF 季調月份，投信近 20 日賣超 {abs(trust_net_lots):,} 張（估算胃納 {dtc:.1f} 天 ≥ 3 天），嚴禁在被動賣壓未宣洩前摸底接刀。",
        )

    return (
        "季調觀察期（影響有限）",
        dtc,
        f"本月（{dt.month}月）為 ETF 季調月份，但近 20 日投信淨動向 {trust_net_lots:+,} 張（胃納 {dtc:.1f} 天 < 3 天），被動盤衝擊相對有限。",
    )


def calculate_position_sizing(
    tech: TechnicalResult,
    total_capital: float = 1_000_000.0,
    risk_pct: float = 1.5,
) -> PositionSizingPlan:
    """依單筆固定風險法 (1%~2%) 與結構前低計算部位規模與盈虧比。"""
    entry = round(tech.latest_close, 2)
    atr = tech.atr_14 if tech.atr_14 > 0 else entry * 0.02

    # 優先以近 20 日波段前低 (HL) 或 1.5*ATR 作為結構防守停損
    raw_stop = min(tech.key_swing_low * 0.99, entry - 1.5 * atr)
    stop_loss = max(0.01, round(raw_stop, 2))
    if stop_loss >= entry:
        stop_loss = max(0.01, round(entry * 0.94, 2))

    risk_per_share = max(0.01, entry - stop_loss)
    stop_loss_pct = round(risk_per_share / entry * 100.0, 2)

    target_1 = round(max(tech.resistance_20d, entry + 2.0 * risk_per_share), 2)
    target_2 = round(entry + 3.0 * risk_per_share, 2)
    rr_ratio = round((target_1 - entry) / risk_per_share, 2)
    meets_rr = rr_ratio >= 2.0

    max_loss_amount = round(total_capital * (risk_pct / 100.0), 0)
    raw_shares = int(max_loss_amount / risk_per_share)
    # 若計算總金額超過總資金，限制在總資金 100% 內
    max_affordable = int(total_capital / entry) if entry > 0 else 0
    suggested_shares = max(0, min(raw_shares, max_affordable))
    suggested_lots = round(suggested_shares / 1000.0, 2)

    return PositionSizingPlan(
        total_capital=total_capital,
        risk_pct=risk_pct,
        max_loss_amount=max_loss_amount,
        entry_price=entry,
        stop_loss_price=stop_loss,
        stop_loss_pct=stop_loss_pct,
        target_price_1=target_1,
        target_price_2=target_2,
        risk_reward_ratio=rr_ratio,
        meets_rr_rule=meets_rr,
        suggested_shares=suggested_shares,
        suggested_lots=suggested_lots,
        pyramid_probe_shares=int(suggested_shares * 0.25),
        pyramid_add_shares=int(suggested_shares * 0.45),
        pyramid_chase_shares=suggested_shares - int(suggested_shares * 0.25) - int(suggested_shares * 0.45),
    )


def evaluate_tw_five_dimensions(
    tech: TechnicalResult,
    tw_flows: Optional[Dict],
    info: Dict[str, Any],
    mode: str = "存股模式",
    total_capital: float = 1_000_000.0,
    risk_pct: float = 1.5,
) -> TwQuantAssessment:
    """執行台股五維度量化打分 (-10 ~ +10 分) 並產出行動方針。"""
    market_ctx = fetch_tw_market_context()
    etf_status, etf_dtc, etf_note = evaluate_etf_rebalance(tech, tw_flows)
    pos_plan = calculate_position_sizing(tech, total_capital=total_capital, risk_pct=risk_pct)

    data_date = tech.df.index[-1].strftime("%Y-%m-%d")

    # 1. 大盤與系統性風險 (25%)
    dim1 = market_ctx.risk_score

    # 2. 籌碼與 ETF 被動流 (25%)
    dim2 = 0.0
    if tw_flows and not tw_flows.get("error"):
        s = tw_flows["summary"]
        foreign = s.get("外資合計(張)", 0)
        trust = s.get("投信合計(張)", 0)
        if trust > 0 and foreign > 0:
            dim2 = 7.5
        elif trust > 0:
            dim2 = 5.0
        elif foreign < 0 and trust < 0:
            dim2 = -7.0
        elif foreign < 0 or trust < 0:
            dim2 = -3.0
        if "剔除踩踏" in etf_status:
            dim2 = min(dim2, -6.0)
        elif "倒貨風險" in etf_status:
            dim2 = min(dim2, 1.0)

    # 3. 型態學與關鍵位階 (20%)
    if "第二階段" in tech.weinstein_stage:
        dim3 = 7.5
    elif "第一階段" in tech.weinstein_stage:
        dim3 = 2.0
    elif "第四階段" in tech.weinstein_stage:
        dim3 = -8.5
    else:
        dim3 = -2.0

    # 4. 盤中/近期量價行為 (15%)
    vol5_ratio = float(tech.df["Vol_Ratio_5"].iloc[-1])
    prev_close = float(tech.df["Close"].iloc[-2]) if len(tech.df) >= 2 else tech.latest_close
    day_chg = tech.latest_close - prev_close
    if vol5_ratio >= 1.5 and day_chg > 0:
        dim4 = 7.0
    elif vol5_ratio >= 1.5 and day_chg < 0:
        dim4 = -6.5
    elif day_chg > 0:
        dim4 = 2.5
    else:
        dim4 = -1.5

    # 5. 風險報酬比與容錯率 (15%)
    if pos_plan.risk_reward_ratio >= 3.0:
        dim5 = 8.0
    elif pos_plan.risk_reward_ratio >= 2.0:
        dim5 = 5.0
    else:
        dim5 = -4.0

    # 模式微調：存股模式加重長均線與基本面表現
    if mode == "存股模式":
        roe = info.get("roe")
        if isinstance(roe, (int, float)) and roe >= 0.15:
            dim3 = min(10.0, dim3 + 1.5)
        if "第四階段" in tech.weinstein_stage:
            dim3 = -9.5  # 存股模式嚴禁第四階段攤平

    weighted = (
        dim1 * 0.25
        + dim2 * 0.25
        + dim3 * 0.20
        + dim4 * 0.15
        + dim5 * 0.15
    )
    total_score = round(max(-10.0, min(10.0, weighted)), 1)

    if total_score >= 5.5:
        score_label = "強偏多"
    elif total_score >= 1.5:
        score_label = "溫和偏多"
    elif total_score > -1.5:
        score_label = "中性震盪"
    elif total_score > -5.5:
        score_label = "偏空整理"
    else:
        score_label = "強偏空警戒"

    # 行動建議與大盤空頭強制濾網
    if not market_ctx.above_ma20 and market_ctx.change_pct <= -1.5:
        action = "空手觀望（大盤急殺，強制禁止多方買訊）"
    elif "第四階段" in tech.weinstein_stage:
        action = "減碼反彈空 / 空手觀望（第四階段空頭架構，嚴禁存股攤平）"
    elif "倒貨風險" in etf_status:
        action = "續抱移動停利（ETF 生效前夕嚴禁追高，逢高分批獲利）"
    elif total_score >= 5.0 and pos_plan.meets_rr_rule:
        action = "拉回支撐做多 / 帶量突破頸線試單"
    elif total_score >= 2.0:
        action = "拉回守穩前低試單（20%~30% 金字塔試單）" if pos_plan.meets_rr_rule else "空手觀望（盈虧比未達 2:1 門檻）"
    else:
        action = "空手觀望（等待右側放量突破與均線轉強）"

    trailing_rule = (
        "跌破 10MA / 前日 K 棒低點，或 ETF 季調生效日前夕高檔爆量轉弱時移動停利出場"
        if mode == "短線模式"
        else "以 50MA（季線）或 150MA（半年線）作為長線移動防守，跌破關鍵週線頸線則減碼"
    )

    dimensions = [
        {"維度": "1. 大盤與系統性風險", "權重": "25%", "分數": round(dim1, 1), "說明": market_ctx.status_label},
        {"維度": "2. 籌碼與 ETF 被動流", "權重": "25%", "分數": round(dim2, 1), "說明": etf_status},
        {"維度": "3. 型態學與關鍵位階", "權重": "20%", "分數": round(dim3, 1), "說明": f"{tech.weinstein_stage}｜{tech.price_structure}"},
        {"維度": "4. 量價攻擊行為", "權重": "15%", "分數": round(dim4, 1), "說明": f"當日量為 5 日均量 {vol5_ratio:.2f} 倍"},
        {"維度": "5. 風險報酬比驗證", "權重": "15%", "分數": round(dim5, 1), "說明": f"盈虧比 {pos_plan.risk_reward_ratio}:1（{'達標' if pos_plan.meets_rr_rule else '未達 2:1 警示'}）"},
    ]

    return TwQuantAssessment(
        mode=mode,
        total_score=total_score,
        score_label=score_label,
        action_recommendation=action,
        dimension_scores=dimensions,
        market_ctx=market_ctx,
        etf_status=etf_status,
        etf_dtc_days=etf_dtc,
        etf_note=etf_note,
        position_plan=pos_plan,
        trailing_exit_rule=trailing_rule,
        data_date=data_date,
    )
