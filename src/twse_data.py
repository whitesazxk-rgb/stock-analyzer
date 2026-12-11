"""TWSE 臺灣證券交易所官方公開資料模組（類股資金佔比與大盤信用交易彙總）。"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import requests

from src.cache import cache


_TWSE_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) StockAnalyzerTW/1.0",
    "Accept": "application/json, text/plain, */*",
}


def _parse_num(raw: Any) -> float:
    """將證交所帶逗號字串轉為浮點數，異常值回傳 0.0。"""
    if raw is None:
        return 0.0
    text = str(raw).replace(",", "").replace("+", "").strip()
    if not text or text in {"--", "-", "N/A"}:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def classify_sector_status(sector_name: str, pct: float) -> Tuple[str, Optional[str]]:
    """依據台股實戰資金佔比門檻判定類股過熱、健康或失血警戒。"""
    if "電子工業" in sector_name or sector_name.startswith("電子類"):
        if pct > 80.0:
            return "極端過熱吸血", f"電子類股資金佔比達 {pct:.1f}% (>80%)，防範多頭力竭或拉積盤出中小"
        if pct < 55.0:
            return "失血警戒", f"電子類股資金佔比僅 {pct:.1f}% (<55%)，主流科技股動能不足"
        if 60.0 <= pct <= 75.0:
            return "健康常態", None
        return "中性觀察", None

    if "航運" in sector_name and pct > 22.0:
        return "異動過熱", f"航運類股佔比達 {pct:.1f}% (>22%)，電子歇息或避險資金升溫"

    if "生技醫療" in sector_name and pct > 8.0:
        return "強烈避險警戒", f"生技醫療佔比達 {pct:.1f}% (>8%)，通常暗示市場避險意識急升"

    if "金融保險" in sector_name and pct > 10.0:
        return "掩護出貨警戒", f"金融類股佔比達 {pct:.1f}% (>10%)，須留意拉金融掩護電子出貨風險"

    return "正常", None


def fetch_twse_sector_flow() -> Dict[str, Any]:
    """抓取 TWSE 各類股盤後成交金額與資金佔比（BFIAMU）。"""
    cache_key = "twse:bfiamu_sector_flow"
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    url = "https://www.twse.com.tw/rwd/zh/afterTrading/BFIAMU?response=json"
    try:
        resp = requests.get(url, headers=_TWSE_HEADERS, timeout=12)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("stat") != "OK" or not payload.get("data"):
            return {
                "date": payload.get("date", "查無"),
                "sectors": [],
                "alerts": [],
                "total_amount_yi": 0.0,
                "error": "證交所目前無類股成交統計（可能為假日或盤後尚未更新）",
            }

        fields = payload.get("fields", [])
        name_idx = 0
        amt_idx = next((i for i, f in enumerate(fields) if "成交金額" in str(f)), 2)

        raw_rows = payload["data"]
        parsed_rows: List[Tuple[str, float]] = []
        total_market_amount = 0.0

        for row in raw_rows:
            if len(row) <= amt_idx:
                continue
            name = str(row[name_idx]).strip()
            amount = _parse_num(row[amt_idx])
            if "發行量加權股價指數" in name or name in {"總計", "合計", "大盤總計"}:
                total_market_amount = max(total_market_amount, amount)
                continue
            if amount > 0:
                parsed_rows.append((name, amount))

        # 若 BFIAMU 未含加權指數總額，採用非子產業大類合計或整體合計
        if total_market_amount <= 0:
            # 排除已知電子細項避免與電子工業類重複加總
            sub_electronic = {"半導體", "電腦及週邊", "光電", "通信網路", "電子零組件", "電子通路", "資訊服務", "其他電子"}
            base_sum = sum(
                amt for name, amt in parsed_rows if not any(sub in name for sub in sub_electronic)
            )
            total_market_amount = base_sum if base_sum > 0 else sum(amt for _, amt in parsed_rows)

        if total_market_amount <= 0:
            return {
                "date": payload.get("date", "查無"),
                "sectors": [],
                "alerts": [],
                "total_amount_yi": 0.0,
                "error": "證交所類股成交金額合計為 0",
            }

        sectors: List[Dict[str, Any]] = []
        alerts: List[str] = []
        for name, amount in parsed_rows:
            pct = round(amount / total_market_amount * 100.0, 2)
            status, alert_msg = classify_sector_status(name, pct)
            if alert_msg:
                alerts.append(alert_msg)
            sectors.append(
                {
                    "類股": name,
                    "成交金額(億元)": round(amount / 1e8, 2),
                    "資金佔比(%)": pct,
                    "狀態": status,
                }
            )

        sectors.sort(key=lambda x: x["資金佔比(%)"], reverse=True)
        result = {
            "date": payload.get("date", "近期"),
            "sectors": sectors,
            "alerts": alerts,
            "total_amount_yi": round(total_market_amount / 1e8, 2),
            "error": None,
        }
        cache.set(cache_key, result, ttl_seconds=3600)
        return result
    except Exception as exc:
        return {
            "date": "查無",
            "sectors": [],
            "alerts": [],
            "total_amount_yi": 0.0,
            "error": f"TWSE 類股資金資料讀取失敗：{exc}",
        }


def fetch_twse_margin_summary() -> Dict[str, Any]:
    """抓取 TWSE 大盤信用交易統計彙總（MI_MARGN）。"""
    cache_key = "twse:mi_margn_summary"
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    url = "https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN?response=json&selectType=MS"
    try:
        resp = requests.get(url, headers=_TWSE_HEADERS, timeout=12)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("stat") != "OK":
            return {"date": payload.get("date", "查無"), "items": [], "error": "證交所目前無信用交易資料"}

        tables = payload.get("tables", [])
        target_rows = []
        for tbl in tables:
            if isinstance(tbl, dict) and tbl.get("data"):
                target_rows = tbl["data"]
                break
        if not target_rows and payload.get("creditList"):
            target_rows = payload["creditList"]

        if not target_rows:
            return {"date": payload.get("date", "查無"), "items": [], "error": "查無大盤融資融券彙總明細"}

        items: List[Dict[str, Any]] = []
        margin_amount_yi = None
        margin_diff_yi = None

        for row in target_rows:
            if len(row) < 6:
                continue
            item_name = str(row[0]).strip()
            prev_bal = _parse_num(row[4])
            curr_bal = _parse_num(row[5])
            diff = curr_bal - prev_bal
            if "融資金額" in item_name:
                # 證交所單位為仟元，換算成億元 (1 億 = 100,000 仟元)
                margin_amount_yi = round(curr_bal / 100_000.0, 2)
                margin_diff_yi = round(diff / 100_000.0, 2)
                items.append(
                    {
                        "項目": "融資金額 (億元)",
                        "前日餘額": round(prev_bal / 100_000.0, 2),
                        "今日餘額": margin_amount_yi,
                        "增減": margin_diff_yi,
                    }
                )
            else:
                items.append(
                    {
                        "項目": item_name,
                        "前日餘額": int(prev_bal),
                        "今日餘額": int(curr_bal),
                        "增減": int(diff),
                    }
                )

        result = {
            "date": payload.get("date", "近期"),
            "margin_amount_yi": margin_amount_yi,
            "margin_diff_yi": margin_diff_yi,
            "items": items,
            "error": None,
        }
        if items:
            cache.set(cache_key, result, ttl_seconds=3600)
        return result
    except Exception as exc:
        return {"date": "查無", "items": [], "error": f"TWSE 信用交易資料讀取失敗：{exc}"}
