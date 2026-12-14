"""市場行情與基本面資料擷取模組（支援台股與美股）。"""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import pandas as pd
import yfinance as yf

from src.cache import cache
from src.config import INDEX_DISPLAY_NAMES, SYMBOL_ALIASES, TW_INDEX_SYMBOLS
from src.tw_realtime import (
    fetch_tw_realtime_quotes,
    get_tw_market_status,
    merge_realtime_into_history,
)


@dataclass
class StockBundle:
    """封裝單一股票的正規化代碼、歷史 K 線與基本面摘要。"""

    symbol: str
    market: str  # "TW" 或 "US"
    history: pd.DataFrame
    info: Dict[str, Any]


def is_index_symbol(symbol: str) -> bool:
    """判斷是否為市場指數代碼（^ 開頭）。"""
    return symbol.strip().startswith("^")


def normalize_symbol(raw_symbol: str) -> list[str]:
    """將使用者輸入的股票或指數代碼轉為候選 yfinance 代碼清單。"""
    raw_stripped = raw_symbol.strip()
    if not raw_stripped:
        return []
    cleaned = raw_stripped.upper()
    if raw_stripped in SYMBOL_ALIASES:
        return [SYMBOL_ALIASES[raw_stripped]]
    if cleaned in SYMBOL_ALIASES:
        return [SYMBOL_ALIASES[cleaned]]
    if cleaned.isdigit():
        # 台股上市優先，若無資料再嘗試上櫃 (.TWO)
        return [f"{cleaned}.TW", f"{cleaned}.TWO"]
    return [cleaned]


def detect_market(symbol: str) -> str:
    """依據代碼後綴或指數代碼判斷市場別。"""
    upper = symbol.upper()
    if upper.endswith(".TW") or upper.endswith(".TWO") or upper in TW_INDEX_SYMBOLS:
        return "TW"
    return "US"


def _flatten_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """確保 yfinance 回傳的 DataFrame 為單層欄位且格式一致。"""
    if df.empty:
        return df
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    expected = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in out.columns]
    out = out[expected].dropna(subset=["Close"])
    out.index = pd.to_datetime(out.index).tz_localize(None)
    return out


def fetch_stock_bundle(
    raw_symbol: str, period: str = "1y", force_refresh: bool = False
) -> Optional[StockBundle]:
    """抓取股票歷史價格與基本面資訊，含本地快取與台股盤中即時價合體。"""
    candidates = normalize_symbol(raw_symbol)
    if not candidates:
        return None

    for symbol in candidates:
        cache_key = f"stock_bundle:{symbol}:{period}"
        market = detect_market(symbol)
        tw_status = get_tw_market_status() if market == "TW" else None
        is_tw_active = bool(
            tw_status and (tw_status["is_open"] or tw_status["is_premarket"])
        )

        hist: Optional[pd.DataFrame] = None
        info: Dict[str, Any] = {}

        if not force_refresh:
            cached = cache.get(cache_key)
            if cached is not None:
                c_hist = pd.DataFrame.from_dict(cached["history"], orient="index")
                if not c_hist.empty:
                    c_hist.index = pd.to_datetime(c_hist.index)
                    hist = c_hist
                    info = dict(cached["info"])

        if hist is None:
            ticker = yf.Ticker(symbol)
            hist = _flatten_ohlcv(
                ticker.history(period=period, interval="1d", auto_adjust=True)
            )
            if hist.empty:
                continue

            try:
                raw_info = ticker.info or {}
            except Exception:
                raw_info = {}

            info = _extract_fundamentals(raw_info, symbol)
            serializable_hist = hist.copy()
            serializable_hist.index = serializable_hist.index.strftime("%Y-%m-%d")
            ttl_sec = 60 if is_tw_active else 900
            cache.set(
                cache_key,
                {"history": serializable_hist.to_dict(orient="index"), "info": info},
                ttl_seconds=ttl_sec,
            )

        if market == "TW" and (is_tw_active or force_refresh):
            try:
                rt_map = fetch_tw_realtime_quotes([symbol], bypass_cache=force_refresh)
                rt_quote = rt_map.get(symbol.upper())
                if rt_quote is not None:
                    hist = merge_realtime_into_history(hist, rt_quote)
                    info["live_quote_time"] = rt_quote.quote_time
                    info["live_quote_source"] = rt_quote.source
                    info["is_live_quote"] = rt_quote.is_live
            except Exception:
                pass

        return StockBundle(
            symbol=symbol,
            market=market,
            history=hist,
            info=info,
        )

    return None


def _extract_fundamentals(raw_info: Dict[str, Any], symbol: str) -> Dict[str, Any]:
    """萃取核心基本面欄位，避免缺失欄位造成後續例外。"""
    upper = symbol.upper()
    is_idx = upper in INDEX_DISPLAY_NAMES
    default_currency = (
        "點"
        if upper in TW_INDEX_SYMBOLS
        else ("TWD" if upper.endswith((".TW", ".TWO")) else "USD")
    )
    return {
        "symbol": symbol,
        "name": INDEX_DISPLAY_NAMES[upper]
        if is_idx
        else (raw_info.get("longName") or raw_info.get("shortName") or symbol),
        "currency": "點" if upper in TW_INDEX_SYMBOLS else raw_info.get("currency", default_currency),
        "sector": "市場指數" if is_idx else (raw_info.get("sector") or "未分類"),
        "industry": "大盤指數" if is_idx else (raw_info.get("industry") or "未分類"),
        "market_cap": raw_info.get("marketCap"),
        "trailing_pe": raw_info.get("trailingPE"),
        "forward_pe": raw_info.get("forwardPE"),
        "price_to_book": raw_info.get("priceToBook"),
        "roe": raw_info.get("returnOnEquity"),
        "revenue_growth": raw_info.get("revenueGrowth"),
        "earnings_growth": raw_info.get("earningsGrowth"),
        "profit_margins": raw_info.get("profitMargins"),
        "free_cashflow": raw_info.get("freeCashflow"),
        "dividend_yield": raw_info.get("dividendYield"),
        "fifty_two_week_high": raw_info.get("fiftyTwoWeekHigh"),
        "fifty_two_week_low": raw_info.get("fiftyTwoWeekLow"),
        "summary": raw_info.get("longBusinessSummary", ""),
    }
