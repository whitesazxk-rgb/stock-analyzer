"""個股財報、法說會與除權息避雷檢查模組。"""

from __future__ import annotations

from datetime import date, datetime
import json
import os
from typing import Any, Dict, List, Optional

import pandas as pd
import yfinance as yf

from src.cache import cache
from src.config import DATA_DIR
from src.market_data import normalize_symbol


STOCK_EVENTS_PATH = os.path.join(DATA_DIR, "stock_events.json")


def _canonical_sym(symbol: str) -> str:
    candidates = normalize_symbol(symbol)
    return candidates[0] if candidates else symbol.strip().upper()


def _to_date(val: Any) -> Optional[date]:
    """盡可能將 yfinance calendar 的各種日期型別轉為 datetime.date。"""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, pd.Timestamp):
        return val.date()
    if isinstance(val, str):
        for fmt in ("%Y-%m-%d", "%Y/%m/%d"):
            try:
                return datetime.strptime(val.strip()[:10], fmt).date()
            except ValueError:
                continue
    return None


def _load_local_stock_events(
    symbol: str,
    days_ahead: int,
    events_path: str,
    ref_date: date,
) -> List[Dict[str, Any]]:
    """從本地 stock_events.json 讀取該標的未來 N 天內的事件。"""
    if not os.path.exists(events_path):
        return []

    target = _canonical_sym(symbol)
    try:
        with open(events_path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except Exception:
        return []

    raw_events = payload.get("events", []) if isinstance(payload, dict) else []
    matched: List[Dict[str, Any]] = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        ev_sym = _canonical_sym(str(ev.get("symbol", "")))
        if ev_sym != target:
            continue
        ev_date = _to_date(ev.get("date"))
        if ev_date is None:
            continue
        delta = (ev_date - ref_date).days
        if 0 <= delta <= days_ahead:
            matched.append(
                {
                    "date": ev_date.strftime("%Y-%m-%d"),
                    "event": str(ev.get("event", "個股重大事件")),
                    "type": str(ev.get("type", "事件")),
                    "days_until": delta,
                    "source": "本地事件檔",
                }
            )
    return matched


def _extract_calendar_pairs(cal: Any) -> List[tuple[str, str, date]]:
    """從 yfinance.Ticker.calendar（dict 或 DataFrame）萃取 (事件名, 類型, 日期)。"""
    pairs: List[tuple[str, str, date]] = []
    if cal is None:
        return pairs

    key_map = {
        "Earnings Date": ("財報公布日", "財報"),
        "Ex-Dividend Date": ("除權息基準/交易日", "除權息"),
        "Dividend Date": ("股利發放日", "股利"),
    }

    if isinstance(cal, dict):
        for k, (ev_name, ev_type) in key_map.items():
            raw_val = cal.get(k)
            items = raw_val if isinstance(raw_val, (list, tuple)) else [raw_val]
            for item in items:
                d = _to_date(item)
                if d is not None:
                    pairs.append((ev_name, ev_type, d))
    elif isinstance(cal, pd.DataFrame) and not cal.empty:
        for k, (ev_name, ev_type) in key_map.items():
            if k in cal.index:
                for val in cal.loc[k].tolist():
                    d = _to_date(val)
                    if d is not None:
                        pairs.append((ev_name, ev_type, d))
            elif k in cal.columns:
                for val in cal[k].tolist():
                    d = _to_date(val)
                    if d is not None:
                        pairs.append((ev_name, ev_type, d))
    return pairs


def _fetch_yf_calendar_events(
    symbol: str, days_ahead: int, ref_date: date
) -> List[Dict[str, Any]]:
    """向 yfinance 查詢財報與除權息日曆（含 12 小時快取與容錯）。"""
    canon = _canonical_sym(symbol)
    if canon.startswith("^"):
        return []

    cache_key = f"event_guard:yf:{canon}"
    cached = cache.get(cache_key)
    if cached is not None:
        pairs_raw = cached
    else:
        try:
            cal = yf.Ticker(canon).calendar
            pairs = _extract_calendar_pairs(cal)
            pairs_raw = [
                {"event": n, "type": t, "date": d.strftime("%Y-%m-%d")}
                for n, t, d in pairs
            ]
            if cal is not None:
                cache.set(cache_key, pairs_raw, ttl_seconds=43200)
        except Exception:
            return []

    results: List[Dict[str, Any]] = []
    for item in pairs_raw:
        d = _to_date(item.get("date"))
        if d is None:
            continue
        delta = (d - ref_date).days
        if 0 <= delta <= days_ahead:
            results.append(
                {
                    "date": d.strftime("%Y-%m-%d"),
                    "event": str(item.get("event", "個股事件")),
                    "type": str(item.get("type", "事件")),
                    "days_until": delta,
                    "source": "Yahoo Finance",
                }
            )
    return results


def check_stock_upcoming_events(
    symbol: str,
    days_ahead: int = 3,
    events_path: str = STOCK_EVENTS_PATH,
    today: Optional[date] = None,
    use_remote: bool = True,
) -> Dict[str, Any]:
    """整合本地事件檔與 Yahoo Finance 日曆，檢查未來 N 天內是否有財報／法說／除權息。"""
    ref_date = today or datetime.now().date()
    combined = _load_local_stock_events(symbol, days_ahead, events_path, ref_date)
    if use_remote:
        combined.extend(_fetch_yf_calendar_events(symbol, days_ahead, ref_date))

    seen = set()
    deduped: List[Dict[str, Any]] = []
    for ev in combined:
        key = (ev["date"], ev["type"])
        if key not in seen:
            seen.add(key)
            deduped.append(ev)

    deduped.sort(key=lambda x: x["days_until"])
    if deduped:
        desc = "、".join(f"{e['event']}({e['date']})" for e in deduped)
        summary = f"未來 {days_ahead} 天內有避雷事件：{desc}"
    else:
        summary = f"未來 {days_ahead} 天內無已知財報／法說或除權息事件"

    return {
        "has_upcoming_event": len(deduped) > 0,
        "events": deduped,
        "summary": summary,
    }
