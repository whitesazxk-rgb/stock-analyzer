"""名人選股追蹤模組（美股 SEC 13F 機構持倉 ＋ 台股三大法人籌碼）。"""

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional
import xml.etree.ElementTree as ET

import requests

from src.cache import cache
from src.config import FAMOUS_INVESTORS_13F, SEC_USER_AGENT


@dataclass
class HoldingRecord:
    """單一機構 13F 持倉明細。"""

    issuer: str
    cusip: str
    value_thousands: int
    shares: int


@dataclass
class Investor13FResult:
    """單一投資大師 / 機構最新 13F 申報摘要。"""

    investor_name: str
    cik: str
    style: str
    filing_date: str
    report_date: str
    top_holdings: List[HoldingRecord]
    error: Optional[str] = None


def _sec_headers() -> Dict[str, str]:
    return {"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}


def fetch_investor_13f(investor: Dict[str, str], top_n: int = 10) -> Investor13FResult:
    """從 SEC EDGAR 抓取指定機構最新一季 13F-HR 持倉資料。"""
    cik = investor["cik"].zfill(10)
    cache_key = f"sec_13f:{cik}"
    cached = cache.get(cache_key)
    if cached is not None:
        return Investor13FResult(
            investor_name=cached["investor_name"],
            cik=cached["cik"],
            style=cached["style"],
            filing_date=cached["filing_date"],
            report_date=cached["report_date"],
            top_holdings=[HoldingRecord(**h) for h in cached["top_holdings"]],
            error=cached.get("error"),
        )

    try:
        sub_url = f"https://data.sec.gov/submissions/CIK{cik}.json"
        resp = requests.get(sub_url, headers=_sec_headers(), timeout=12)
        resp.raise_for_status()
        data = resp.json()

        recent = data.get("filings", {}).get("recent", {})
        forms = recent.get("form", [])
        accessions = recent.get("accessionNumber", [])
        filing_dates = recent.get("filingDate", [])
        report_dates = recent.get("reportDate", [])

        idx_13f = next((i for i, f in enumerate(forms) if f == "13F-HR"), None)
        if idx_13f is None:
            return Investor13FResult(
                investor_name=investor["name"],
                cik=cik,
                style=investor["style"],
                filing_date="",
                report_date="",
                top_holdings=[],
                error="近期申報紀錄中找不到 13F-HR 報告",
            )

        accession_no_dash = accessions[idx_13f].replace("-", "")
        cik_int = str(int(cik))
        filing_date = filing_dates[idx_13f]
        report_date = report_dates[idx_13f]

        # 取得該次申報資料夾內的檔案列表，找出 infotable XML
        index_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_no_dash}/index.json"
        idx_resp = requests.get(index_url, headers=_sec_headers(), timeout=12)
        idx_resp.raise_for_status()
        items = idx_resp.json().get("directory", {}).get("item", [])

        xml_candidates = [
            it["name"]
            for it in items
            if it["name"].lower().endswith(".xml")
            and "primary_doc" not in it["name"].lower()
        ]
        if not xml_candidates:
            raise ValueError("找不到 13F 持倉 XML 明細檔")

        # 優先選擇檔案較大或檔名含 infotable 的 XML
        xml_candidates.sort(key=lambda n: ("info" not in n.lower(), n))
        xml_url = f"https://www.sec.gov/Archives/edgar/data/{cik_int}/{accession_no_dash}/{xml_candidates[0]}"
        xml_resp = requests.get(xml_url, headers=_sec_headers(), timeout=15)
        xml_resp.raise_for_status()

        holdings = _parse_13f_xml(xml_resp.text)
        # 依持倉市值排序並合併同一公司不同批次
        merged: Dict[str, HoldingRecord] = {}
        for h in holdings:
            key = h.issuer.upper()
            if key in merged:
                merged[key].value_thousands += h.value_thousands
                merged[key].shares += h.shares
            else:
                merged[key] = h

        sorted_holdings = sorted(
            merged.values(), key=lambda x: x.value_thousands, reverse=True
        )[:top_n]

        payload = {
            "investor_name": investor["name"],
            "cik": cik,
            "style": investor["style"],
            "filing_date": filing_date,
            "report_date": report_date,
            "top_holdings": [h.__dict__ for h in sorted_holdings],
            "error": None,
        }
        cache.set(cache_key, payload, ttl_seconds=86400)
        return Investor13FResult(
            investor_name=investor["name"],
            cik=cik,
            style=investor["style"],
            filing_date=filing_date,
            report_date=report_date,
            top_holdings=sorted_holdings,
        )
    except Exception as exc:
        return Investor13FResult(
            investor_name=investor["name"],
            cik=cik,
            style=investor["style"],
            filing_date="",
            report_date="",
            top_holdings=[],
            error=f"SEC 13F 資料讀取失敗：{exc}",
        )


def _parse_13f_xml(xml_text: str) -> List[HoldingRecord]:
    """解析 SEC 13F XML 持倉表（相容不同命名空間）。"""
    root = ET.fromstring(xml_text)
    records: List[HoldingRecord] = []

    for elem in root.iter():
        if elem.tag.endswith("infoTable"):
            issuer = ""
            cusip = ""
            value = 0
            shares = 0
            for child in elem:
                tag = child.tag.split("}")[-1]
                if tag == "nameOfIssuer" and child.text:
                    issuer = child.text.strip()
                elif tag == "cusip" and child.text:
                    cusip = child.text.strip()
                elif tag == "value" and child.text:
                    try:
                        value = int(float(child.text.strip()))
                    except ValueError:
                        value = 0
                elif tag == "shrsOrPrnAmt":
                    for sub in child:
                        if sub.tag.split("}")[-1] == "sshPrnamt" and sub.text:
                            try:
                                shares = int(float(sub.text.strip()))
                            except ValueError:
                                shares = 0
            if issuer:
                records.append(
                    HoldingRecord(
                        issuer=issuer,
                        cusip=cusip,
                        value_thousands=value,
                        shares=shares,
                    )
                )
    return records


def check_guru_matches_for_stock(company_name: str, symbol: str) -> List[Dict[str, str]]:
    """檢查追蹤的名人機構 13F 前 25 大持倉是否包含該美股。"""
    matches: List[Dict[str, str]] = []
    # 取公司名稱前幾個關鍵字比對（例如 NVIDIA CORP -> NVIDIA）
    clean_words = [
        w for w in company_name.upper().replace(",", "").replace(".", "").split()
        if w not in {"INC", "CORP", "CORPORATION", "LTD", "CO", "PLC", "THE", "HOLDINGS"}
    ]
    keyword = clean_words[0] if clean_words else symbol.upper()

    for inv in FAMOUS_INVESTORS_13F:
        res = fetch_investor_13f(inv, top_n=25)
        if res.error:
            continue
        for h in res.top_holdings:
            if keyword and keyword in h.issuer.upper():
                matches.append(
                    {
                        "機構名稱": res.investor_name,
                        "投資風格": res.style,
                        "持倉標的": h.issuer,
                        "申報市值(千美元)": f"{h.value_thousands:,}",
                        "資料基準日": res.report_date or res.filing_date,
                    }
                )
                break
    return matches


def fetch_tw_institutional_flows(symbol: str, days: int = 20) -> Dict:
    """透過 FinMind 公開資料抓取台股個股或大盤近 N 日三大法人買賣超。"""
    upper_sym = symbol.upper()
    is_market_total = upper_sym in {"^TWII", "^TWOII"}
    stock_id = "MARKET_TOTAL" if is_market_total else symbol.replace(".TW", "").replace(".TWO", "")
    cache_key = f"tw_inst:{stock_id}:{days}"
    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    start_date = (datetime.now() - timedelta(days=days * 2)).strftime("%Y-%m-%d")
    url = "https://api.finmindtrade.com/api/v4/data"
    if is_market_total:
        params = {
            "dataset": "TaiwanStockTotalInstitutionalInvestors",
            "start_date": start_date,
        }
    else:
        params = {
            "dataset": "TaiwanStockInstitutionalInvestorsBuySell",
            "data_id": stock_id,
            "start_date": start_date,
        }
    try:
        resp = requests.get(url, params=params, timeout=12)
        resp.raise_for_status()
        payload = resp.json()
        rows = payload.get("data", [])
        if not rows:
            return {"records": [], "summary": {}, "error": "近期無三大法人資料"}

        if is_market_total:
            # 彙整每個交易日的外資、投信、自營商淨買賣超（億元）
            daily_total: Dict[str, Dict[str, Any]] = {}
            for r in rows:
                d = r.get("date", "")
                name = r.get("name", "")
                net_ntd = float(r.get("buy", 0)) - float(r.get("sell", 0))
                net_yi = net_ntd / 1e8
                if d not in daily_total:
                    daily_total[d] = {"日期": d, "外資": 0.0, "投信": 0.0, "自營商": 0.0}
                if "Foreign_Investor" in name:
                    daily_total[d]["外資"] += net_yi
                elif "Investment_Trust" in name:
                    daily_total[d]["投信"] += net_yi
                elif "Dealer" in name:
                    daily_total[d]["自營商"] += net_yi

            sorted_days = sorted(daily_total.values(), key=lambda x: x["日期"])[-days:]
            for item in sorted_days:
                item["外資"] = round(item["外資"], 2)
                item["投信"] = round(item["投信"], 2)
                item["自營商"] = round(item["自營商"], 2)
            summary = {
                "外資合計": round(sum(x["外資"] for x in sorted_days), 2),
                "投信合計": round(sum(x["投信"] for x in sorted_days), 2),
                "自營商合計": round(sum(x["自營商"] for x in sorted_days), 2),
            }
            result = {
                "records": sorted_days,
                "summary": summary,
                "unit": "億元",
                "is_market_total": True,
                "error": None,
            }
            cache.set(cache_key, result, ttl_seconds=3600)
            return result

        # 彙整每個交易日的外資、投信、自營商淨買賣超（張數）
        daily: Dict[str, Dict[str, int]] = {}
        for r in rows:
            d = r.get("date", "")
            name = r.get("name", "")
            net_shares = int(r.get("buy", 0)) - int(r.get("sell", 0))
            net_lots = round(net_shares / 1000)
            if d not in daily:
                daily[d] = {"日期": d, "外資": 0, "投信": 0, "自營商": 0}
            if "Foreign_Investor" in name:
                daily[d]["外資"] += net_lots
            elif "Investment_Trust" in name:
                daily[d]["投信"] += net_lots
            elif "Dealer" in name:
                daily[d]["自營商"] += net_lots

        sorted_days = sorted(daily.values(), key=lambda x: x["日期"])[-days:]
        summary = {
            "外資合計(張)": sum(x["外資"] for x in sorted_days),
            "投信合計(張)": sum(x["投信"] for x in sorted_days),
            "自營商合計(張)": sum(x["自營商"] for x in sorted_days),
        }
        result = {
            "records": sorted_days,
            "summary": summary,
            "unit": "張",
            "is_market_total": False,
            "error": None,
        }
        cache.set(cache_key, result, ttl_seconds=3600)
        return result
    except Exception as exc:
        return {"records": [], "summary": {}, "error": f"台股三大法人資料讀取失敗：{exc}"}
