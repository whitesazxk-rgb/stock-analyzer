"""台股盤中即時行情模組（TWSE MIS 官方即時報價 ＋ 盤中 K 線合體 ＋ 5 分 K / VWAP）。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import threading
import time
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

try:
    TAIPEI_TZ = ZoneInfo("Asia/Taipei")
except Exception:
    TAIPEI_TZ = timezone(timedelta(hours=8))

_TWSE_MIS_API_URL = "https://mis.twse.com.tw/stock/api/getStockInfo.jsp"
_TWSE_MIS_WARMUP_URL = "https://mis.twse.com.tw/stock/index.jsp"
_TWSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    ),
    "Referer": "https://mis.twse.com.tw/stock/fibest.jsp",
    "Accept": "application/json, text/javascript, */*; q=0.01",
}

_CACHE_LOCK = threading.Lock()
_MEM_CACHE: Dict[str, Tuple[float, Any]] = {}
_INTRADAY_CACHE: Dict[str, Tuple[float, pd.DataFrame]] = {}


@dataclass
class RealtimeQuote:
    """台股／加權指數盤中即時報價資料結構。"""

    symbol: str
    name: str
    price: float
    prev_close: float
    change: float
    change_pct: float
    open_price: float
    high_price: float
    low_price: float
    volume_lots: int
    best_bids: List[Tuple[float, int]] = field(default_factory=list)
    best_asks: List[Tuple[float, int]] = field(default_factory=list)
    quote_time: str = ""
    trade_date: str = ""
    source: str = "TWSE MIS 即時"
    is_live: bool = True
    is_estimated: bool = False
    error: str = ""


def get_tw_market_status(now: Optional[datetime] = None) -> Dict[str, Any]:
    """判斷目前台灣股市交易時段狀態（盤前試撮 / 盤中 / 休市）。"""
    if now is None:
        dt = datetime.now(TAIPEI_TZ)
    elif now.tzinfo is None:
        dt = now.replace(tzinfo=TAIPEI_TZ)
    else:
        dt = now.astimezone(TAIPEI_TZ)

    hhmm = dt.hour * 100 + dt.minute
    is_weekday = dt.weekday() < 5

    if is_weekday and 830 <= hhmm < 900:
        is_open = False
        is_premarket = True
        label = "🟡 盤前試撮合 (08:30~09:00)"
    elif is_weekday and 900 <= hhmm <= 1335:
        is_open = True
        is_premarket = False
        label = "🟢 台股盤中即時交易中 (09:00~13:30)"
    else:
        is_open = False
        is_premarket = False
        label = "⚪ 台股目前休市／已收盤"

    return {
        "is_open": is_open,
        "is_premarket": is_premarket,
        "label": label,
        "taipei_time": dt.strftime("%Y-%m-%d %H:%M:%S"),
        "trade_date": dt.strftime("%Y-%m-%d"),
    }


def to_twse_mis_channel(symbol: str) -> Optional[str]:
    """將 yfinance 代碼轉換為 TWSE MIS ex_ch 頻道代碼。"""
    s = symbol.strip().upper()
    if not s:
        return None
    if s == "^TWII":
        return "tse_t00.tw"
    if s.endswith(".TW"):
        code = s[:-3]
        return f"tse_{code}.tw" if code else None
    if s.endswith(".TWO"):
        code = s[:-4]
        return f"otc_{code}.tw" if code else None
    if s.isdigit():
        return f"tse_{s}.tw"
    return None


def _to_float(val: Any) -> float:
    if val is None:
        return 0.0
    text = str(val).strip().replace(",", "")
    if not text or text == "-":
        return 0.0
    try:
        num = float(text)
        return num if np.isfinite(num) else 0.0
    except Exception:
        return 0.0


def _to_int(val: Any) -> int:
    num = _to_float(val)
    return int(round(num)) if num > 0 else 0


def _parse_five_levels(prices_raw: Any, vols_raw: Any) -> List[Tuple[float, int]]:
    if not prices_raw:
        return []
    p_parts = [p.strip() for p in str(prices_raw).split("_") if p.strip() and p.strip() != "-"]
    v_parts = [v.strip() for v in str(vols_raw or "").split("_") if v.strip() and v.strip() != "-"]
    levels: List[Tuple[float, int]] = []
    for idx, p_str in enumerate(p_parts[:5]):
        p_val = _to_float(p_str)
        if p_val <= 0:
            continue
        v_val = _to_int(v_parts[idx]) if idx < len(v_parts) else 0
        levels.append((round(p_val, 2), v_val))
    return levels


def parse_twse_mis_item(
    item: Dict[str, Any], original_symbol: str
) -> Optional[RealtimeQuote]:
    """解析單筆 TWSE MIS JSON 回傳資料為 RealtimeQuote。"""
    if not isinstance(item, dict):
        return None

    prev_close = _to_float(item.get("y"))
    open_p = _to_float(item.get("o"))
    high_p = _to_float(item.get("h"))
    low_p = _to_float(item.get("l"))
    vol_lots = _to_int(item.get("v"))
    best_bids = _parse_five_levels(item.get("b"), item.get("g"))
    best_asks = _parse_five_levels(item.get("a"), item.get("f"))

    z_val = _to_float(item.get("z"))
    is_estimated = False
    if z_val > 0:
        price = z_val
    else:
        is_estimated = True
        if best_bids and best_asks:
            price = (best_bids[0][0] + best_asks[0][0]) / 2.0
        elif best_bids:
            price = best_bids[0][0]
        elif best_asks:
            price = best_asks[0][0]
        elif open_p > 0:
            price = open_p
        else:
            price = prev_close

    if price <= 0:
        return None

    price = round(price, 2)
    if open_p <= 0:
        open_p = price
    high_p = round(max(high_p, price), 2) if high_p > 0 else price
    low_p = round(min(low_p, price), 2) if low_p > 0 else price

    if prev_close > 0:
        change = round(price - prev_close, 2)
        change_pct = round((price / prev_close - 1.0) * 100.0, 2)
    else:
        change = 0.0
        change_pct = 0.0

    d_raw = str(item.get("d", "")).strip()
    if len(d_raw) == 8 and d_raw.isdigit():
        trade_date = f"{d_raw[:4]}-{d_raw[4:6]}-{d_raw[6:8]}"
    else:
        trade_date = get_tw_market_status()["trade_date"]

    quote_time = str(item.get("t", "")).strip()
    name = str(item.get("n") or original_symbol).strip()

    return RealtimeQuote(
        symbol=original_symbol,
        name=name,
        price=price,
        prev_close=round(prev_close, 2),
        change=change,
        change_pct=change_pct,
        open_price=round(open_p, 2),
        high_price=high_p,
        low_price=low_p,
        volume_lots=vol_lots,
        best_bids=best_bids,
        best_asks=best_asks,
        quote_time=quote_time,
        trade_date=trade_date,
        source="TWSE MIS 官方即時" + (" (試撮/參考價)" if is_estimated else ""),
        is_live=True,
        is_estimated=is_estimated,
    )


def _fallback_yfinance_quote(symbol: str) -> Optional[RealtimeQuote]:
    """當 TWSE MIS 無回應時，使用 yfinance 快速備援取得最新價格。"""
    try:
        ticker = yf.Ticker(symbol)
        hist = ticker.history(period="5d", interval="1d", auto_adjust=True)
        if hist is None or hist.empty:
            return None
        if isinstance(hist.columns, pd.MultiIndex):
            hist.columns = hist.columns.get_level_values(0)
        hist = hist.dropna(subset=["Close"])
        if hist.empty:
            return None

        last_row = hist.iloc[-1]
        prev_close = float(hist["Close"].iloc[-2]) if len(hist) >= 2 else float(last_row["Close"])
        price = float(last_row["Close"])
        open_p = float(last_row.get("Open", price))
        high_p = float(last_row.get("High", price))
        low_p = float(last_row.get("Low", price))
        raw_vol = float(last_row.get("Volume", 0.0) or 0.0)

        try:
            fi = ticker.fast_info
            lp = getattr(fi, "last_price", None)
            pc = getattr(fi, "previous_close", None)
            if lp and float(lp) > 0:
                price = float(lp)
            if pc and float(pc) > 0:
                prev_close = float(pc)
        except Exception:
            pass

        price = round(price, 2)
        prev_close = round(prev_close, 2)
        change = round(price - prev_close, 2) if prev_close > 0 else 0.0
        change_pct = round((price / prev_close - 1.0) * 100.0, 2) if prev_close > 0 else 0.0
        vol_lots = int(round(raw_vol)) if symbol.startswith("^") else int(round(raw_vol / 1000.0))

        last_idx = hist.index[-1]
        trade_date = (
            last_idx.strftime("%Y-%m-%d")
            if hasattr(last_idx, "strftime")
            else str(last_idx)[:10]
        )

        return RealtimeQuote(
            symbol=symbol,
            name="台灣加權指數" if symbol == "^TWII" else symbol,
            price=price,
            prev_close=prev_close,
            change=change,
            change_pct=change_pct,
            open_price=round(open_p, 2),
            high_price=round(max(high_p, price), 2),
            low_price=round(min(low_p, price) if low_p > 0 else price, 2),
            volume_lots=max(0, vol_lots),
            quote_time=get_tw_market_status()["taipei_time"].split(" ")[1],
            trade_date=trade_date,
            source="Yahoo Finance 備援報價",
            is_live=False,
            is_estimated=False,
        )
    except Exception:
        return None


def fetch_tw_realtime_quotes(
    symbols: List[str], timeout: float = 6.0, bypass_cache: bool = False
) -> Dict[str, RealtimeQuote]:
    """批量取得台股／加權指數盤中即時報價（含 4 秒記憶體短快取與 Yahoo 備援）。"""
    channel_to_syms: Dict[str, List[str]] = {}
    ordered_syms: List[str] = []
    for raw in symbols:
        sym = str(raw).strip().upper()
        if not sym:
            continue
        if sym not in ordered_syms:
            ordered_syms.append(sym)
        ch = to_twse_mis_channel(sym)
        if ch:
            channel_to_syms.setdefault(ch, []).append(sym)

    results: Dict[str, RealtimeQuote] = {}
    now_ts = time.time()
    need_fetch_channels: List[str] = []

    if not bypass_cache:
        with _CACHE_LOCK:
            for ch, syms in channel_to_syms.items():
                all_hit = True
                for s in syms:
                    entry = _MEM_CACHE.get(f"mis:{s}")
                    if entry is not None and (now_ts - entry[0]) <= 4.0:
                        results[s] = entry[1]
                    else:
                        all_hit = False
                if not all_hit:
                    need_fetch_channels.append(ch)
    else:
        need_fetch_channels = list(channel_to_syms.keys())

    if need_fetch_channels:
        ex_ch = "|".join(need_fetch_channels)
        msg_array: List[Dict[str, Any]] = []
        try:
            sess = requests.Session()
            sess.headers.update(_TWSE_HEADERS)
            params = {
                "ex_ch": ex_ch,
                "json": "1",
                "delay": "0",
                "_": str(int(time.time() * 1000)),
            }
            resp = sess.get(_TWSE_MIS_API_URL, params=params, timeout=timeout)
            data = resp.json() if resp.status_code == 200 else {}
            msg_array = data.get("msgArray") or []

            # 若第一次未帶 cookie 導致空回應，先暖身取得 JSESSIONID 再重試一次
            if not msg_array:
                sess.get(_TWSE_MIS_WARMUP_URL, timeout=timeout)
                params["_"] = str(int(time.time() * 1000))
                resp = sess.get(_TWSE_MIS_API_URL, params=params, timeout=timeout)
                data = resp.json() if resp.status_code == 200 else {}
                msg_array = data.get("msgArray") or []
        except Exception:
            msg_array = []

        for item in msg_array:
            ex_code = str(item.get("ex", "")).strip().lower()
            c_code = str(item.get("c", "")).strip()
            ch_key = f"{ex_code}_{c_code}.tw" if ex_code and c_code else ""
            target_syms = channel_to_syms.get(ch_key, [])
            if not target_syms and c_code:
                for ch, syms in channel_to_syms.items():
                    if f"_{c_code.lower()}." in ch.lower():
                        target_syms = syms
                        break
            for target_sym in target_syms:
                parsed = parse_twse_mis_item(item, target_sym)
                if parsed is not None:
                    results[target_sym] = parsed
                    with _CACHE_LOCK:
                        _MEM_CACHE[f"mis:{target_sym}"] = (time.time(), parsed)

    # 針對 MIS 尚未取回之台股標的，啟用 Yahoo Finance 備援
    for sym in ordered_syms:
        if sym not in results and to_twse_mis_channel(sym) is not None:
            fb = _fallback_yfinance_quote(sym)
            if fb is not None:
                results[sym] = fb
                with _CACHE_LOCK:
                    _MEM_CACHE[f"mis:{sym}"] = (time.time(), fb)

    return results


def merge_realtime_into_history(
    hist: pd.DataFrame, quote: Optional[RealtimeQuote]
) -> pd.DataFrame:
    """將盤中即時報價合體至歷史日 K 線最後一根（或新增今日 K 棒）。"""
    if hist is None or hist.empty or quote is None or quote.price <= 0:
        return hist

    out = hist.copy()
    for col in ("Open", "High", "Low", "Close", "Volume"):
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").astype(float)

    try:
        trade_ts = pd.to_datetime(quote.trade_date).normalize()
    except Exception:
        trade_ts = pd.to_datetime(get_tw_market_status()["trade_date"]).normalize()

    last_ts = pd.to_datetime(out.index[-1]).normalize()
    vol_val = (
        float(quote.volume_lots)
        if quote.symbol.startswith("^")
        else float(quote.volume_lots * 1000)
    )
    open_v = float(quote.open_price) if quote.open_price > 0 else float(quote.price)
    high_v = float(max(quote.high_price, quote.price))
    low_v = float(quote.low_price) if quote.low_price > 0 else float(quote.price)
    low_v = min(low_v, float(quote.price))

    if last_ts == trade_ts:
        last_idx = out.index[-1]
        cur_open = float(out.at[last_idx, "Open"])
        cur_high = float(out.at[last_idx, "High"])
        cur_low = float(out.at[last_idx, "Low"])
        cur_vol = float(out.at[last_idx, "Volume"]) if "Volume" in out.columns else 0.0

        if not np.isfinite(cur_open) or cur_open <= 0:
            out.at[last_idx, "Open"] = open_v
        out.at[last_idx, "High"] = max(cur_high if np.isfinite(cur_high) else 0.0, high_v)
        valid_lows = [v for v in (cur_low, low_v) if np.isfinite(v) and v > 0]
        if valid_lows:
            out.at[last_idx, "Low"] = min(valid_lows)
        out.at[last_idx, "Close"] = float(quote.price)
        if "Volume" in out.columns:
            out.at[last_idx, "Volume"] = max(
                cur_vol if np.isfinite(cur_vol) else 0.0, vol_val
            )
    elif trade_ts > last_ts:
        new_row = {
            "Open": open_v,
            "High": high_v,
            "Low": low_v,
            "Close": float(quote.price),
            "Volume": vol_val,
        }
        new_df = pd.DataFrame([new_row], index=pd.DatetimeIndex([trade_ts]))
        for col in out.columns:
            if col not in new_df.columns:
                new_df[col] = np.nan
        out = pd.concat([out, new_df[out.columns]])

    return out


def fetch_intraday_5m(symbol: str) -> pd.DataFrame:
    """抓取今日 5 分 K 線與累計均價線 (VWAP)，含 30 秒短快取。"""
    sym = symbol.strip().upper()
    if not sym:
        return pd.DataFrame()

    now_ts = time.time()
    with _CACHE_LOCK:
        cached = _INTRADAY_CACHE.get(sym)
        if cached is not None and (now_ts - cached[0]) <= 30.0:
            return cached[1].copy()

    try:
        df = yf.Ticker(sym).history(period="1d", interval="5m", auto_adjust=True)
        if df is None or df.empty:
            return pd.DataFrame()
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df[[c for c in ("Open", "High", "Low", "Close", "Volume") if c in df.columns]].dropna(
            subset=["Close"]
        )
        if df.empty:
            return pd.DataFrame()

        df = df.copy()
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce").astype(float)

        if hasattr(df.index, "tz") and df.index.tz is not None:
            df.index = df.index.tz_convert(TAIPEI_TZ).tz_localize(None)
        else:
            df.index = pd.to_datetime(df.index)

        vol = df["Volume"].fillna(0.0) if "Volume" in df.columns else pd.Series(0.0, index=df.index)
        cum_vol = vol.cumsum()
        if float(cum_vol.iloc[-1]) > 0:
            df["VWAP"] = (df["Close"] * vol).cumsum() / cum_vol.replace(0.0, np.nan)
            df["VWAP"] = df["VWAP"].bfill().ffill()
        else:
            df["VWAP"] = df["Close"].expanding().mean()

        with _CACHE_LOCK:
            _INTRADAY_CACHE[sym] = (time.time(), df.copy())
        return df
    except Exception:
        return pd.DataFrame()
