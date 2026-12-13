"""大盤與個股反攻點／跌深搶反彈雷達（5MA 站穩 ＋ 向下跳空缺口回補偵測 ＋ 半倉短打風控）。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import pandas as pd

from src.market_data import fetch_stock_bundle, normalize_symbol
from src.technical import compute_indicators


@dataclass
class GapInfo:
    """向下跳空缺口區間資訊。"""

    gap_date: str
    gap_low: float  # 跳空當日最高價（缺口下緣）
    gap_high: float  # 跳空前一日最低價（缺口上緣／完整回補目標價）
    filled: bool


@dataclass
class ReboundSignal:
    """單一標的之反攻階梯判定與半倉搶反彈短打計畫。"""

    symbol: str
    name: str
    market: str
    latest_close: float
    rebound_score: float  # 0 ~ 100
    rebound_stage: str
    bias_20d_pct: float
    rsi_14: float
    rsi_min_5d: float
    above_ma5: bool
    days_above_ma5: int
    no_new_low_3d: bool
    gap_status: str
    nearest_gap: Optional[GapInfo]
    stop_loss_price: float
    stop_loss_pct: float
    target_1: float
    target_2: float
    rebound_rr_ratio: float
    suggested_half_shares: int
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    action_advice: str = ""


def detect_downside_gaps(
    df: pd.DataFrame, lookback: int = 15
) -> Tuple[Optional[GapInfo], Optional[GapInfo]]:
    """掃描近 N 個交易日內的向下跳空缺口，回傳 (最近未回補缺口, 近3日剛回補缺口)。"""
    if df is None or df.empty or len(df) < 3:
        return None, None

    sub = df.tail(lookback + 1)
    latest_close = float(sub["Close"].iloc[-1])
    n = len(sub)

    nearest_unfilled: Optional[GapInfo] = None
    recently_filled: Optional[GapInfo] = None

    for i in range(1, n):
        prev_low = float(sub["Low"].iloc[i - 1])
        curr_high = float(sub["High"].iloc[i])
        if curr_high < prev_low:
            gap_date = (
                sub.index[i].strftime("%Y-%m-%d")
                if hasattr(sub.index[i], "strftime")
                else str(sub.index[i])[:10]
            )
            fill_idx: Optional[int] = None
            for j in range(i + 1, n):
                if float(sub["High"].iloc[j]) >= prev_low:
                    fill_idx = j
                    break

            is_filled = fill_idx is not None
            info = GapInfo(
                gap_date=gap_date,
                gap_low=round(curr_high, 2),
                gap_high=round(prev_low, 2),
                filled=is_filled,
            )
            if not is_filled and prev_low > latest_close * 0.99:
                nearest_unfilled = info
            elif is_filled and fill_idx is not None and (n - 1 - fill_idx) <= 2:
                recently_filled = info

    return nearest_unfilled, recently_filled


def analyze_rebound_setup(
    df: pd.DataFrame,
    symbol: str,
    name: str,
    market: str,
    total_capital: float = 1_000_000.0,
) -> ReboundSignal:
    """計算單一標的之跌深反攻階梯、缺口位置與半倉短打風控點位。"""
    ind = compute_indicators(df)
    latest = ind.iloc[-1]
    latest_close = round(float(latest["Close"]), 2)
    sma5 = float(latest["SMA_5"])
    sma20 = float(latest["SMA_20"])
    sma50 = float(latest["SMA_50"])
    atr = float(latest["ATR_14"]) if float(latest["ATR_14"]) > 0 else latest_close * 0.02

    bias_20d_pct = round((latest_close / sma20 - 1.0) * 100.0, 2) if sma20 > 0 else 0.0
    rsi_14 = round(float(latest["RSI_14"]), 1)
    rsi_min_5d = round(float(ind["RSI_14"].tail(5).min()), 1)

    above_ma5 = latest_close > sma5
    days_above_ma5 = 0
    for idx in range(len(ind) - 1, -1, -1):
        if float(ind["Close"].iloc[idx]) > float(ind["SMA_5"].iloc[idx]):
            days_above_ma5 += 1
        else:
            break

    # 近 3 日不再破前 10 日低點（止跌築腳訊號）
    if len(ind) >= 8:
        low_3d = float(ind["Low"].tail(3).min())
        prior_low_10d = float(ind["Low"].iloc[max(0, len(ind) - 13) : len(ind) - 3].min())
        no_new_low_3d = low_3d >= prior_low_10d * 0.998
    else:
        no_new_low_3d = float(ind["Low"].iloc[-1]) >= float(ind["Low"].tail(3).min())

    # 計算最近收盤是否收紅或有長下影線
    o_p = float(latest["Open"]) if float(latest["Open"]) > 0 else latest_close
    l_p = float(latest["Low"])
    h_p = float(latest["High"])
    bar_range = max(0.0001, h_p - l_p)
    lower_shadow_ratio = (min(o_p, latest_close) - l_p) / bar_range
    is_bull_or_hammer = (latest_close > o_p) or (lower_shadow_ratio >= 0.4)

    max_vol_ratio_3d = float(ind["Vol_Ratio_5"].tail(3).max())
    unfilled_gap, recent_filled_gap = detect_downside_gaps(ind, lookback=15)

    # 缺口狀態說明
    if recent_filled_gap is not None:
        gap_status = f"✅ 近 3 日已回補缺口 ({recent_filled_gap.gap_date} 上緣 {recent_filled_gap.gap_high:,.2f})"
        display_gap = recent_filled_gap
    elif unfilled_gap is not None:
        gap_status = f"🎯 上方未補缺口 ({unfilled_gap.gap_date}: {unfilled_gap.gap_low:,.2f}~{unfilled_gap.gap_high:,.2f})"
        display_gap = unfilled_gap
    else:
        gap_status = "近 15 日無未回補向下跳空缺口"
        display_gap = None

    is_oversold_context = (
        (bias_20d_pct <= -3.5)
        or (rsi_min_5d <= 38.0)
        or (unfilled_gap is not None)
        or (recent_filled_gap is not None)
        or (latest_close <= float(latest["BB_Lower"]) * 1.02)
    )

    reasons: List[str] = []
    warnings: List[str] = []
    creating_5d_low = float(ind["Low"].iloc[-1]) <= float(ind["Low"].tail(5).min())

    # 5 種反攻階段與分數判定
    if not is_oversold_context:
        stage = "⚪ 非跌深區間（請看順勢選股）"
        score = 35.0
        reasons.append(f"20MA 乖離 {bias_20d_pct:+.1f}%、近期 RSI 最低 {rsi_min_5d:.1f}，未達跌深反彈條件。")
        advice = "非跌深超跌標的，請依「1~4週多空選股」順勢操作即可。"
    elif not above_ma5 and creating_5d_low:
        stage = "🔴 仍在急殺探底（禁止接刀）"
        score = 15.0
        warnings.append("股價仍在 5MA 之下且持續創近 5 日新低，空頭慣性未止。")
        advice = "禁止進場接刀！等待連續 3 日不破低並重新站上 5MA 再觀察。"
    elif above_ma5 and recent_filled_gap is not None and max_vol_ratio_3d >= 1.2:
        stage = "🔥 第3階：帶量回補缺口確認"
        base_s = 76.0
        if days_above_ma5 >= 2:
            base_s += 6.0
        if rsi_min_5d <= 35.0:
            base_s += 5.0
        if bias_20d_pct <= -5.0:
            base_s += 4.0
        if is_bull_or_hammer:
            base_s += 3.0
        score = min(98.0, round(base_s, 1))
        reasons.append(f"已連續 {days_above_ma5} 日站穩 5MA ({sma5:,.2f}) 且近 3 日量比達 {max_vol_ratio_3d:.1f} 倍帶量回補向下缺口。")
        advice = "短線反攻確認！可依半倉短打紀律操作，以月線或上方目標價分批獲利。"
    elif above_ma5 and no_new_low_3d:
        stage = "🟢 第2階：站穩 5MA 反攻起跑"
        base_s = 63.0
        if days_above_ma5 >= 2:
            base_s += 6.0
        if rsi_min_5d <= 35.0:
            base_s += 6.0
        if bias_20d_pct <= -6.0:
            base_s += 5.0
        if max_vol_ratio_3d >= 1.2:
            base_s += 4.0
        score = min(88.0, round(base_s, 1))
        reasons.append(f"近 3 日不再破底且收盤站上 5MA ({sma5:,.2f})，短線止跌反攻點火。")
        if unfilled_gap is not None:
            reasons.append(f"上方壓力與回補目標看跳空缺口上緣 {unfilled_gap.gap_high:,.2f}。")
        advice = "反攻起跑！僅限半倉（0.75% 風險）試單，破近 3 日低點無條件停損。"
    else:
        stage = "🟡 第1階：超跌止跌左側觀察"
        base_s = 42.0
        if rsi_min_5d <= 30.0:
            base_s += 7.0
            reasons.append(f"近 5 日 RSI 曾探低至 {rsi_min_5d:.1f} 超賣區。")
        if bias_20d_pct <= -8.0:
            base_s += 6.0
            reasons.append(f"距月線 (20MA) 負乖離達 {bias_20d_pct:.1f}%。")
        if is_bull_or_hammer:
            base_s += 4.0
            reasons.append("近期 K 線出現收紅或長下影線承接買盤。")
        score = min(60.0, round(base_s, 1))
        warnings.append(f"尚未正式站穩 5MA ({sma5:,.2f}) 或仍未脫離前低壓迫。")
        advice = "列入左側雷達追蹤，務必等收盤站上 5MA 再動手，切勿提前重壓。"

    # 半倉短打風控試算 (0.75% 風險上限，最多投入總資金 20%)
    raw_stop = round(float(ind["Low"].tail(3).min()) * 0.995, 2)
    stop_loss = raw_stop if raw_stop < latest_close else round(latest_close * 0.96, 2)
    risk_per_share = max(0.01, latest_close - stop_loss)
    stop_pct = round(risk_per_share / latest_close * 100.0, 2) if latest_close > 0 else 0.0

    if unfilled_gap is not None and unfilled_gap.gap_high > latest_close * 1.005:
        target_1 = round(unfilled_gap.gap_high, 2)
    elif sma20 > latest_close * 1.01:
        target_1 = round(sma20, 2)
    else:
        target_1 = round(latest_close + 2.0 * atr, 2)

    target_2 = round(max(target_1 * 1.02, sma20, sma50, latest_close + 3.0 * atr), 2)
    rr_ratio = round((target_1 - latest_close) / risk_per_share, 2)

    if rr_ratio < 1.5 and is_oversold_context:
        warnings.append(f"反彈空間至 {target_1:,.2f} 的盈虧比僅 {rr_ratio:.2f}:1 (<1.5:1)，肉太少建議觀望。")

    half_risk_budget = float(total_capital) * 0.0075
    max_position_cap = int((float(total_capital) * 0.20) / latest_close) if latest_close > 0 else 0
    raw_shares = int(half_risk_budget / risk_per_share)
    suggested_half_shares = max(0, min(raw_shares, max_position_cap))

    return ReboundSignal(
        symbol=symbol,
        name=name,
        market=market,
        latest_close=latest_close,
        rebound_score=score,
        rebound_stage=stage,
        bias_20d_pct=bias_20d_pct,
        rsi_14=rsi_14,
        rsi_min_5d=rsi_min_5d,
        above_ma5=above_ma5,
        days_above_ma5=days_above_ma5,
        no_new_low_3d=no_new_low_3d,
        gap_status=gap_status,
        nearest_gap=display_gap,
        stop_loss_price=stop_loss,
        stop_loss_pct=stop_pct,
        target_1=target_1,
        target_2=target_2,
        rebound_rr_ratio=rr_ratio,
        suggested_half_shares=suggested_half_shares,
        reasons=reasons,
        warnings=warnings,
        action_advice=advice,
    )


def _scan_one_rebound(symbol: str, total_capital: float) -> Optional[ReboundSignal]:
    try:
        bundle = fetch_stock_bundle(symbol, period="6mo")
        if bundle is None or bundle.history.empty:
            return None
        return analyze_rebound_setup(
            df=bundle.history,
            symbol=bundle.symbol,
            name=str(bundle.info.get("name", bundle.symbol)),
            market=bundle.market,
            total_capital=total_capital,
        )
    except Exception:
        return None


def scan_market_and_stocks_rebound(
    symbols: List[str],
    total_capital: float = 1_000_000.0,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """掃描大盤 (^TWII, ^SOX) 與候選個股的反攻與搶反彈訊號。"""
    market_benchmarks: List[ReboundSignal] = []
    for idx_sym in ("^TWII", "^SOX"):
        sig = _scan_one_rebound(idx_sym, total_capital)
        if sig is not None:
            market_benchmarks.append(sig)

    unique_syms: List[str] = []
    seen = set()
    for raw in symbols:
        text = str(raw).strip()
        if not text:
            continue
        cands = normalize_symbol(text)
        canon = cands[0] if cands else text.upper()
        if canon.upper() not in seen and not canon.startswith("^"):
            seen.add(canon.upper())
            unique_syms.append(canon)

    signals: List[ReboundSignal] = []
    failed: List[str] = []
    total = len(unique_syms)
    done = 0

    with ThreadPoolExecutor(max_workers=4) as executor:
        fut_map = {
            executor.submit(_scan_one_rebound, sym, total_capital): sym
            for sym in unique_syms
        }
        for fut in as_completed(fut_map):
            sym = fut_map[fut]
            done += 1
            if progress_callback is not None:
                progress_callback(done, total, sym)
            try:
                res = fut.result()
                if res is not None:
                    signals.append(res)
                else:
                    failed.append(sym)
            except Exception:
                failed.append(sym)

    signals.sort(key=lambda x: (x.rebound_score, -x.bias_20d_pct), reverse=True)
    return {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "market_benchmarks": market_benchmarks,
        "stock_signals": signals,
        "failed_symbols": failed,
    }
