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
    key_support_price: float = 0.0
    support_source: str = ""
    bottom_pattern: str = ""
    false_breakdown_status: str = ""
    breakdown_count: int = 0
    latest_vol_ratio: float = 1.0
    hit_ma60_resistance: bool = False
    ma60_resistance_alert: str = ""
    is_resilient_leader: bool = False


def detect_support_and_false_breakdown(
    df: pd.DataFrame, lookback: int = 60
) -> Dict[str, Any]:
    """偵測關鍵長下影線／波段支撐、多重底結構與「假跌破只能有一次」低量洗盤狀態。"""
    default_res: Dict[str, Any] = {
        "key_support_price": 0.0,
        "support_date": "",
        "support_source": "",
        "bottom_touches": 0,
        "bottom_pattern": "資料不足",
        "breakdown_count": 0,
        "false_breakdown_status": "資料不足",
        "latest_vol_ratio": 1.0,
        "is_low_vol_false_breakdown": False,
        "is_confirmed_breakdown": False,
    }
    if df is None or df.empty or len(df) < 5:
        return default_res

    if "Vol_Ratio" not in df.columns or "SMA_60" not in df.columns:
        ind = compute_indicators(df)
    else:
        ind = df

    sub = ind.tail(lookback)
    if sub.empty:
        return default_res

    if len(sub) >= 15:
        base_win = sub.iloc[:-5]
    elif len(sub) >= 8:
        base_win = sub.iloc[:-3]
    else:
        base_win = sub

    base_min_low = float(base_win["Low"].min())
    best_shadow_low: Optional[float] = None
    best_shadow_pos: Optional[int] = None

    for pos in range(len(base_win)):
        row = base_win.iloc[pos]
        o_p = float(row["Open"]) if float(row["Open"]) > 0 else float(row["Close"])
        c_p = float(row["Close"])
        h_p = float(row["High"])
        l_p = float(row["Low"])
        bar_range = max(0.0001, h_p - l_p)
        lower_shadow_ratio = (min(o_p, c_p) - l_p) / bar_range
        if l_p <= base_min_low * 1.06 and lower_shadow_ratio >= 0.45:
            if best_shadow_low is None or l_p < best_shadow_low:
                best_shadow_low = l_p
                best_shadow_pos = pos

    if best_shadow_pos is not None and best_shadow_low is not None:
        support_pos = best_shadow_pos
        key_support = round(best_shadow_low, 2)
        idx_val = base_win.index[support_pos]
        support_date = idx_val.strftime("%Y-%m-%d") if hasattr(idx_val, "strftime") else str(idx_val)[:10]
        support_source = f"長下影線支撐 ({support_date})"
    else:
        min_idx_label = base_win["Low"].idxmin()
        support_pos = int(base_win.index.get_loc(min_idx_label)) if isinstance(base_win.index.get_loc(min_idx_label), (int,)) else 0
        key_support = round(float(base_win["Low"].iloc[support_pos]), 2)
        idx_val = base_win.index[support_pos]
        support_date = idx_val.strftime("%Y-%m-%d") if hasattr(idx_val, "strftime") else str(idx_val)[:10]
        support_source = f"波段低點 ({support_date})"

    # 多重底偵測（間隔至少 4 個交易日且 Low 落在 key_support ±2.5% 內）
    bottom_touches = 0
    last_touch_pos = -10
    low_band = key_support * 0.975
    high_band = key_support * 1.025
    for pos in range(len(sub)):
        l_val = float(sub["Low"].iloc[pos])
        if low_band <= l_val <= high_band and (pos - last_touch_pos) >= 4:
            bottom_touches += 1
            last_touch_pos = pos

    if bottom_touches >= 4:
        bottom_pattern = f"複合型多重底（回測 {bottom_touches} 次）"
    elif bottom_touches == 3:
        bottom_pattern = "三重底結構（回測 3 次）"
    elif bottom_touches == 2:
        bottom_pattern = "雙底 / W底結構（回測 2 次）"
    else:
        bottom_pattern = "單一低點支撐"

    # 假跌破與「假跌破只能有一次」追蹤
    threshold = key_support * 0.998
    scan_start = support_pos + 1 if (support_pos + 1) < len(sub) else max(0, len(sub) - 25)
    breakdown_count = 0
    episode_vol_ratio = 1.0
    last_break_idx = -1
    in_breakdown = False
    if scan_start > 0 and float(sub["Close"].iloc[scan_start - 1]) < threshold:
        in_breakdown = True

    for pos in range(scan_start, len(sub)):
        c_val = float(sub["Close"].iloc[pos])
        vr_raw = sub["Vol_Ratio"].iloc[pos]
        vr = float(vr_raw) if pd.notna(vr_raw) and float(vr_raw) > 0 else 1.0
        if c_val < threshold:
            if not in_breakdown:
                breakdown_count += 1
                episode_vol_ratio = vr
                last_break_idx = pos
                in_breakdown = True
        else:
            in_breakdown = False

    latest_close = float(sub["Close"].iloc[-1])
    latest_vr_raw = sub["Vol_Ratio"].iloc[-1]
    latest_vol_ratio = round(float(latest_vr_raw) if pd.notna(latest_vr_raw) and float(latest_vr_raw) > 0 else 1.0, 2)
    days_since_last_break = (len(sub) - 1 - last_break_idx) if last_break_idx >= 0 else 999

    is_low_vol_false_breakdown = False
    is_confirmed_breakdown = False

    if latest_close < threshold:
        if breakdown_count <= 1 and episode_vol_ratio < 0.85:
            is_low_vol_false_breakdown = True
            false_breakdown_status = (
                f"🟡 疑似第 1 次低量假跌破洗盤（量比 {episode_vol_ratio:.2f}x < 0.85x，觀察隔日站回；二度破底強制停損）"
            )
        elif breakdown_count >= 2:
            is_confirmed_breakdown = True
            false_breakdown_status = (
                f"🚨 第 {breakdown_count} 次跌破關鍵支撐 {key_support:,.2f}（違反假跌破限一次鐵律，強制停損）"
            )
        else:
            is_confirmed_breakdown = True
            false_breakdown_status = (
                f"🚨 帶量真跌破支撐 {key_support:,.2f}（量比 {episode_vol_ratio:.2f}x），確認破底停損"
            )
    else:
        if breakdown_count == 1 and days_since_last_break <= 5 and episode_vol_ratio < 0.85:
            is_low_vol_false_breakdown = True
            false_breakdown_status = (
                f"🔥 第 1 次低量假跌破已站回支撐 {key_support:,.2f}（洗盤完成買點；再度跌破無條件停損）"
            )
        elif latest_close <= key_support * 1.03:
            false_breakdown_status = f"🟢 回測關鍵支撐 {key_support:,.2f} 附近守穩"
        else:
            false_breakdown_status = f"正常運行於支撐 {key_support:,.2f} 上方"

    return {
        "key_support_price": key_support,
        "support_date": support_date,
        "support_source": support_source,
        "bottom_touches": bottom_touches,
        "bottom_pattern": bottom_pattern,
        "breakdown_count": breakdown_count,
        "false_breakdown_status": false_breakdown_status,
        "latest_vol_ratio": latest_vol_ratio,
        "is_low_vol_false_breakdown": is_low_vol_false_breakdown,
        "is_confirmed_breakdown": is_confirmed_breakdown,
    }


def detect_ma60_resistance(df: pd.DataFrame) -> Dict[str, Any]:
    """偵測股價反彈是否逼近下彎季線 (60MA) 反壓區，觸發減倉 40% 提醒。"""
    default_res: Dict[str, Any] = {
        "sma60": 0.0,
        "is_ma60_down": False,
        "dist_to_ma60_pct": 0.0,
        "hit_ma60_resistance": False,
        "alert": "",
    }
    if df is None or df.empty or len(df) < 2:
        return default_res

    ind = compute_indicators(df) if "SMA_60" not in df.columns else df
    sma60_raw = ind["SMA_60"].iloc[-1]
    prev_idx = -6 if len(ind) >= 6 else 0
    sma60_prev_raw = ind["SMA_60"].iloc[prev_idx]

    if pd.isna(sma60_raw) or float(sma60_raw) <= 0:
        return default_res

    sma60_now = round(float(sma60_raw), 2)
    sma60_prev = float(sma60_prev_raw) if pd.notna(sma60_prev_raw) else sma60_now
    latest_close = float(ind["Close"].iloc[-1])

    is_ma60_down = sma60_now > 0 and sma60_now < sma60_prev * 0.999
    dist_to_ma60_pct = round((latest_close / sma60_now - 1.0) * 100.0, 2)
    hit_ma60_resistance = is_ma60_down and (-3.5 <= dist_to_ma60_pct <= 0.8)

    if hit_ma60_resistance:
        alert = (
            f"📉 觸及下彎季線 60MA ({sma60_now:,.2f}) 反壓（距離 {dist_to_ma60_pct:+.1f}%）："
            f"建議先減碼 40%，待回測右肩支撐再接回"
        )
    elif is_ma60_down and latest_close < sma60_now:
        alert = (
            f"上方有下彎季線 60MA ({sma60_now:,.2f}) 反壓（距離 {dist_to_ma60_pct:+.1f}%），"
            f"反彈接近時留意減倉 4 成"
        )
    else:
        alert = ""

    return {
        "sma60": sma60_now,
        "is_ma60_down": is_ma60_down,
        "dist_to_ma60_pct": dist_to_ma60_pct,
        "hit_ma60_resistance": hit_ma60_resistance,
        "alert": alert,
    }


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
    market_weak: bool = False,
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
    sup_info = detect_support_and_false_breakdown(ind, lookback=60)
    ma60_info = detect_ma60_resistance(ind)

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

    key_support_price = float(sup_info["key_support_price"])
    is_low_vol_fb = bool(sup_info["is_low_vol_false_breakdown"])
    is_confirmed_bd = bool(sup_info["is_confirmed_breakdown"])
    bottom_touches = int(sup_info["bottom_touches"])
    hit_ma60_res = bool(ma60_info["hit_ma60_resistance"])
    ma60_alert = str(ma60_info["alert"])

    if is_low_vol_fb and key_support_price > 0 and latest_close >= key_support_price * 0.998:
        score = min(98.0, round(score + 5.0, 1))
        reasons.append(sup_info["false_breakdown_status"])
    elif is_low_vol_fb:
        warnings.append(sup_info["false_breakdown_status"])
    elif is_confirmed_bd:
        warnings.append(sup_info["false_breakdown_status"])

    if hit_ma60_res and ma60_alert:
        warnings.append(ma60_alert)

    is_resilient_leader = False
    if (
        market_weak
        and not is_confirmed_bd
        and key_support_price > 0
        and latest_close >= key_support_price * 0.985
        and (no_new_low_3d or is_low_vol_fb or bottom_touches >= 2)
    ):
        is_resilient_leader = True
        score = min(98.0, round(score + 4.0, 1))
        reasons.append("🛡️ 大盤破底抗跌領頭羊（大盤測低時仍守住關鍵支撐打底）")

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
        key_support_price=key_support_price,
        support_source=str(sup_info["support_source"]),
        bottom_pattern=str(sup_info["bottom_pattern"]),
        false_breakdown_status=str(sup_info["false_breakdown_status"]),
        breakdown_count=int(sup_info["breakdown_count"]),
        latest_vol_ratio=float(sup_info["latest_vol_ratio"]),
        hit_ma60_resistance=hit_ma60_res,
        ma60_resistance_alert=ma60_alert,
        is_resilient_leader=is_resilient_leader,
    )


def _scan_one_rebound(
    symbol: str,
    total_capital: float,
    market_weak: bool = False,
) -> Optional[ReboundSignal]:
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
            market_weak=market_weak,
        )
    except Exception:
        return None


def _is_benchmark_weak(sig: Optional[ReboundSignal]) -> bool:
    if sig is None:
        return False
    return (
        not sig.above_ma5
        or "禁止接刀" in sig.rebound_stage
        or sig.bias_20d_pct <= -2.0
    )


def scan_market_and_stocks_rebound(
    symbols: List[str],
    total_capital: float = 1_000_000.0,
    progress_callback: Optional[Callable[[int, int, str], None]] = None,
) -> Dict[str, Any]:
    """掃描大盤 (^TWII, ^SOX) 與候選個股的反攻與搶反彈訊號。"""
    market_benchmarks: List[ReboundSignal] = []
    bench_map: Dict[str, ReboundSignal] = {}
    for idx_sym in ("^TWII", "^SOX"):
        sig = _scan_one_rebound(idx_sym, total_capital)
        if sig is not None:
            market_benchmarks.append(sig)
            bench_map[idx_sym] = sig

    tw_weak = _is_benchmark_weak(bench_map.get("^TWII"))
    us_weak = _is_benchmark_weak(bench_map.get("^SOX"))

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

    def _pick_weak_flag(sym: str) -> bool:
        upper = sym.upper()
        if upper.endswith(".TW") or upper.endswith(".TWO"):
            return tw_weak
        return us_weak

    with ThreadPoolExecutor(max_workers=4) as executor:
        fut_map = {
            executor.submit(_scan_one_rebound, sym, total_capital, _pick_weak_flag(sym)): sym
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
        "market_weak": {"TW": tw_weak, "US": us_weak},
        "stock_signals": signals,
        "failed_symbols": failed,
    }
