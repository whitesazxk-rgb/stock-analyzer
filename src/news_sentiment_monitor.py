"""消息面與風險預警模組：整合台灣財經 RSS、隔夜美股半導體/匯率、總經行事曆與 AI 情緒風險燈號。"""

from __future__ import annotations

import argparse
from calendar import timegm
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
import json
import os
import re
from typing import Any, Dict, List, Optional

from bs4 import BeautifulSoup
import feedparser
import requests
import yfinance as yf

from src.cache import cache
from src.config import DATA_DIR, NEGATIVE_KEYWORDS, POSITIVE_KEYWORDS
from src.guru_tracker import fetch_tw_institutional_flows


TAIWAN_FINANCE_RSS_FEEDS = [
    ("鉅亨網台股", "https://news.cnyes.com/rss/cat/tw_stock"),
    ("鉅亨網美股", "https://news.cnyes.com/rss/cat/us_stock"),
    (
        "Google News 財經備援",
        "https://news.google.com/rss/search?q=%E5%8F%B0%E8%82%A1+%E5%8D%8A%E5%B0%8E%E9%AB%94+OR+%E8%81%AF%E6%BA%96%E6%9C%83+OR+%E5%A4%96%E8%B3%87&hl=zh-TW&gl=TW&ceid=TW:zh-Hant",
    ),
]

MONITOR_KEYWORDS = ["聯準會", "通膨", "AI", "半導體", "外資", "關稅"]
MACRO_EVENTS_PATH = os.path.join(DATA_DIR, "macro_events.json")

_KEYWORD_SECTOR_MAP = {
    "聯準會": "金融與高估值成長股",
    "通膨": "消費與公用事業",
    "AI": "AI 伺服器與算力供應鏈",
    "半導體": "半導體與晶圓代工",
    "外資": "大型權值股（台積電/電子權值）",
    "關稅": "出口製造與網通/電子組裝",
}


@dataclass
class OvernightMarketSnapshot:
    """隔夜費半 (^SOX)、美元兌台幣 (TWD=X)、VIX、恐懼貪婪與前日外資買賣超快照。"""

    sox_close: Optional[float]
    sox_change_pct: Optional[float]
    twd_close: Optional[float]
    twd_change_pct: Optional[float]
    data_date: str
    foreign_net_billion: Optional[float] = None
    foreign_date: str = "查無"
    vix_close: Optional[float] = None
    vix_change_pct: Optional[float] = None
    vix_ma50: Optional[float] = None
    fear_greed_score: Optional[float] = None
    fear_greed_rating: str = ""


@dataclass
class MacroEvent:
    """近期重大總經事件項目。"""

    date: str
    event: str
    importance: str
    impact_note: str
    days_until: int


@dataclass
class FilteredNewsItem:
    """經過 24 小時與關鍵字篩選的新聞條目。"""

    title: str
    summary: str
    link: str
    published: str
    source: str
    matched_keywords: List[str]


@dataclass
class SentimentAnalysisResult:
    """AI / 規則情緒量化分析結果。"""

    sentiment_score: int  # -5 ~ +5
    key_risks: List[str]  # 最多 3 點
    affected_sectors: List[str]
    used_ai: bool
    note: str = ""


@dataclass
class PreMarketRiskReport:
    """每日盤前消息面與風險預警完整報告。"""

    generated_at: str
    risk_light: str  # "紅燈" | "黃燈" | "綠燈"
    risk_action: str
    risk_reason: str
    overnight: OvernightMarketSnapshot
    sentiment: SentimentAnalysisResult
    upcoming_events: List[MacroEvent]
    news_items: List[FilteredNewsItem]
    markdown_summary: str
    risk_score: float = 0.0
    circuit_breaker_triggered: bool = False
    risk_breakdown: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """轉為可序列化之字典，方便寫入 JSON、Google Sheets 或 Webhook。"""
        return asdict(self)


def _clean_html(raw_html: str) -> str:
    """清除 RSS 摘要中的 HTML 標籤並壓縮空白。"""
    if not raw_html:
        return ""
    text = BeautifulSoup(raw_html, "html.parser").get_text(" ", strip=True)
    return re.sub(r"\s+", " ", text).strip()


def _parse_entry_datetime(entry: Any) -> Optional[datetime]:
    """解析 feedparser 條目時間為 UTC datetime。"""
    parsed = entry.get("published_parsed") or entry.get("updated_parsed")
    if parsed:
        try:
            return datetime.fromtimestamp(timegm(parsed), tz=timezone.utc)
        except Exception:
            return None
    return None


def fetch_taiwan_finance_news(
    hours: int = 24, keywords: Optional[List[str]] = None
) -> List[FilteredNewsItem]:
    """抓取台灣財經 RSS，篩選過去 N 小時內含指定關鍵字之新聞。"""
    target_keywords = keywords or MONITOR_KEYWORDS
    kw_key = ",".join(target_keywords)
    cache_key = f"premarket_news:{hours}:{kw_key}"
    cached = cache.get(cache_key)
    if cached is not None:
        return [FilteredNewsItem(**item) for item in cached]

    now_utc = datetime.now(timezone.utc)
    cutoff = now_utc - timedelta(hours=hours)
    seen_titles = set()
    filtered: List[FilteredNewsItem] = []

    for source_name, url in TAIWAN_FINANCE_RSS_FEEDS:
        try:
            feed = feedparser.parse(url)
            for entry in getattr(feed, "entries", []):
                title = (entry.get("title") or "").strip()
                if not title or title in seen_titles:
                    continue

                pub_dt = _parse_entry_datetime(entry)
                if pub_dt is not None and pub_dt < cutoff:
                    continue

                summary = _clean_html(entry.get("summary") or entry.get("description") or "")
                haystack = f"{title} {summary}".lower()
                matched = [kw for kw in target_keywords if kw.lower() in haystack]
                if not matched:
                    continue

                seen_titles.add(title)
                pub_str = (
                    pub_dt.astimezone(timezone(timedelta(hours=8))).strftime("%Y-%m-%d %H:%M")
                    if pub_dt is not None
                    else (entry.get("published") or "近期")
                )
                filtered.append(
                    FilteredNewsItem(
                        title=title,
                        summary=summary[:240],
                        link=entry.get("link") or "",
                        published=pub_str,
                        source=source_name,
                        matched_keywords=matched,
                    )
                )
                if len(filtered) >= 25:
                    break
        except Exception:
            continue
        if len(filtered) >= 25:
            break

    if filtered:
        cache.set(cache_key, [asdict(item) for item in filtered], ttl_seconds=900)
    return filtered


def _fetch_latest_pair(symbol: str) -> tuple[Optional[float], Optional[float], str]:
    """抓取單一指數或匯率最新收盤與日漲跌幅 (%)。"""
    try:
        hist = yf.Ticker(symbol).history(period="5d", interval="1d", auto_adjust=True)
        if hist.empty:
            return None, None, "查無"
        closes = hist["Close"].dropna()
        if closes.empty:
            return None, None, "查無"
        latest = float(closes.iloc[-1])
        data_date = closes.index[-1].strftime("%Y-%m-%d")
        if len(closes) >= 2 and float(closes.iloc[-2]) != 0:
            prev = float(closes.iloc[-2])
            chg_pct = round((latest - prev) / prev * 100.0, 2)
        else:
            chg_pct = 0.0
        return round(latest, 2), chg_pct, data_date
    except Exception:
        return None, None, "查無"


_FG_RATING_ZH = {
    "extreme fear": "極度恐懼",
    "fear": "恐懼",
    "neutral": "中性",
    "greed": "貪婪",
    "extreme greed": "極度貪婪",
}


def fetch_cnn_fear_greed() -> tuple[Optional[float], str]:
    """抓取 CNN 恐懼與貪婪指數 (Fear & Greed Index)。"""
    url = "https://production.dataviz.cnn.io/index/fearandgreed/graphdata"
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/125.0.0.0 Safari/537.36",
        "Accept": "application/json, text/plain, */*",
    }
    try:
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()
        fg = resp.json().get("fear_and_greed", {})
        score = fg.get("score")
        raw_rating = str(fg.get("rating", "")).strip().lower()
        if score is None:
            return None, ""
        zh_rating = _FG_RATING_ZH.get(raw_rating, raw_rating or "未知")
        return round(float(score), 1), zh_rating
    except Exception:
        return None, ""


def _fetch_vix_with_ma50() -> tuple[Optional[float], Optional[float], Optional[float]]:
    """抓取 ^VIX 最新收盤、漲跌幅與 50 日均線。"""
    try:
        hist = yf.Ticker("^VIX").history(period="3mo", interval="1d", auto_adjust=True)
        if hist.empty:
            return None, None, None
        closes = hist["Close"].dropna()
        if closes.empty:
            return None, None, None
        latest = float(closes.iloc[-1])
        prev = float(closes.iloc[-2]) if len(closes) >= 2 and float(closes.iloc[-2]) != 0 else latest
        chg_pct = round((latest - prev) / prev * 100.0, 2) if prev else 0.0
        ma50 = round(float(closes.rolling(50, min_periods=1).mean().iloc[-1]), 2)
        return round(latest, 2), chg_pct, ma50
    except Exception:
        return None, None, None


def evaluate_market_extreme_signal(
    vix_close: Optional[float],
    vix_ma50: Optional[float],
    fg_score: Optional[float],
) -> List[str]:
    """依 VIX 與恐懼貪婪指數產出市場極值與勝率參考提示。"""
    signals: List[str] = []
    if vix_close is not None:
        if vix_close >= 30:
            signals.append(f"🔥 VIX 處於恐慌高檔（{vix_close:.2f} ≥ 30），歷史統計多接近短中期超賣反彈區。")
        elif vix_close <= 13:
            signals.append(f"⚠️ VIX 極度低檔（{vix_close:.2f} ≤ 13），市場過度自滿，留意突發波動。")
        elif vix_ma50 is not None and vix_close > vix_ma50 * 1.25:
            signals.append(f"⚠️ VIX 顯著高於 50 日均線（{vix_close:.2f} vs {vix_ma50:.2f}），短線避險情緒升溫。")

    if fg_score is not None:
        if fg_score < 20:
            signals.append(f"🔥 CNN 恐懼貪婪指數處於極度恐懼（{fg_score:.1f} < 20），中長線逆向佈局勝率偏高。")
        elif fg_score > 80:
            signals.append(f"⚠️ CNN 恐懼貪婪指數處於極度貪婪（{fg_score:.1f} > 80），建議收緊停利、避免追高。")

    if not signals:
        signals.append("⚖️ VIX 與恐懼貪婪情緒指標目前處於常態區間，無極端逆向訊號。")
    return signals


def fetch_overnight_indicators() -> OvernightMarketSnapshot:
    """透過 yfinance、CNN 與 FinMind 抓取隔夜費半、台幣、VIX、恐懼貪婪與外資買賣超。"""
    cache_key = "premarket_overnight:SOX_TWD_FOREIGN_VIX"
    cached = cache.get(cache_key)
    if cached is not None:
        return OvernightMarketSnapshot(**cached)

    sox_close, sox_chg, sox_date = _fetch_latest_pair("^SOX")
    twd_close, twd_chg, twd_date = _fetch_latest_pair("TWD=X")
    vix_close, vix_chg, vix_ma50 = _fetch_vix_with_ma50()
    fg_score, fg_rating = fetch_cnn_fear_greed()
    data_date = sox_date if sox_date != "查無" else twd_date

    foreign_net: Optional[float] = None
    foreign_date = "查無"
    try:
        tw_flows = fetch_tw_institutional_flows("^TWII", days=5)
        records = tw_flows.get("records", []) if isinstance(tw_flows, dict) else []
        if records:
            latest_rec = records[-1]
            foreign_net = float(latest_rec.get("外資", 0.0))
            foreign_date = str(latest_rec.get("日期", "查無"))
    except Exception:
        pass

    snapshot = OvernightMarketSnapshot(
        sox_close=sox_close,
        sox_change_pct=sox_chg,
        twd_close=twd_close,
        twd_change_pct=twd_chg,
        data_date=data_date,
        foreign_net_billion=foreign_net,
        foreign_date=foreign_date,
        vix_close=vix_close,
        vix_change_pct=vix_chg,
        vix_ma50=vix_ma50,
        fear_greed_score=fg_score,
        fear_greed_rating=fg_rating,
    )
    if any(x is not None for x in (sox_close, twd_close, vix_close)):
        cache.set(cache_key, asdict(snapshot), ttl_seconds=900)
    return snapshot


def check_upcoming_macro_events(
    days_ahead: int = 3,
    events_path: str = MACRO_EVENTS_PATH,
    today: Optional[date] = None,
) -> List[MacroEvent]:
    """讀取 macro_events.json，檢查未來 N 天內是否有重大總經事件。"""
    if not os.path.exists(events_path):
        return []

    ref_date = today or datetime.now().date()
    try:
        with open(events_path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
    except Exception:
        return []

    raw_events = payload.get("events", []) if isinstance(payload, dict) else []
    upcoming: List[MacroEvent] = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        importance = str(ev.get("importance", "high")).lower()
        if importance == "low":
            continue
        date_str = str(ev.get("date", "")).strip()
        try:
            ev_date = datetime.strptime(date_str, "%Y-%m-%d").date()
        except ValueError:
            continue
        delta = (ev_date - ref_date).days
        if 0 <= delta <= days_ahead:
            upcoming.append(
                MacroEvent(
                    date=date_str,
                    event=str(ev.get("event", "未命名總經事件")),
                    importance=importance,
                    impact_note=str(ev.get("impact_note", "")),
                    days_until=delta,
                )
            )

    upcoming.sort(key=lambda x: x.days_until)
    return upcoming


def _strip_json_fences(raw_text: str) -> str:
    """移除模型可能輸出的 Markdown JSON 圍欄。"""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _rule_based_news_sentiment(
    news_items: List[FilteredNewsItem], note: str = "純關鍵字量化模式（未啟用 Gemini AI）"
) -> SentimentAnalysisResult:
    """無 API Key 或呼叫失敗時的純規則情緒與風險摘要降級方案。"""
    if not news_items:
        return SentimentAnalysisResult(
            sentiment_score=0,
            key_risks=["過去 24 小時未偵測到符合關鍵字之重大財經新聞，建議維持常態觀察。"],
            affected_sectors=["大盤權值", "半導體"],
            used_ai=False,
            note=note,
        )

    net_points = 0
    neg_titles: List[str] = []
    sector_hits: List[str] = []

    for item in news_items:
        text = f"{item.title} {item.summary}".lower()
        pos = sum(1 for kw in POSITIVE_KEYWORDS if kw in text)
        neg = sum(1 for kw in NEGATIVE_KEYWORDS if kw in text)
        net_points += pos - neg
        if neg > pos and len(neg_titles) < 3:
            neg_titles.append(f"負面訊息：{item.title}")
        for kw in item.matched_keywords:
            sec = _KEYWORD_SECTOR_MAP.get(kw)
            if sec and sec not in sector_hits:
                sector_hits.append(sec)

    avg = net_points / len(news_items)
    score = max(-5, min(5, int(round(avg * 2.5))))

    key_risks = neg_titles[:3]
    if not key_risks:
        key_risks = [f"重點新聞追蹤：{item.title}" for item in news_items[:2]]
    if len(key_risks) < 3 and sector_hits:
        key_risks.append(f"主要題材集中在：{'、'.join(sector_hits[:3])}，留意短線波動。")

    return SentimentAnalysisResult(
        sentiment_score=score,
        key_risks=key_risks[:3],
        affected_sectors=sector_hits or ["半導體", "AI 供應鏈"],
        used_ai=False,
        note=note,
    )


def analyze_news_with_llm(
    news_items: List[FilteredNewsItem], api_key: str = ""
) -> SentimentAnalysisResult:
    """將篩選後的 24 小時新聞送交 Gemini API 量化為結構化 JSON 情緒分數與風險摘要。"""
    effective_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not effective_key or not news_items:
        note = "過去 24 小時無符合條件新聞" if not news_items else "未設定 Gemini API Key，使用規則情緒量化"
        return _rule_based_news_sentiment(news_items, note=note)

    titles_sig = "|".join(item.title[:30] for item in news_items[:8])
    cache_key = f"premarket_llm:{hash(titles_sig)}"
    cached = cache.get(cache_key)
    if cached is not None:
        return SentimentAnalysisResult(**cached)

    news_digest = "\n".join(
        f"- [{item.source}] {item.title}｜摘要：{item.summary[:120]}"
        for item in news_items[:15]
    )
    prompt = f"""你是台股盤前風險控管分析師。請分析以下過去 24 小時包含關鍵字（聯準會、通膨、AI、半導體、外資、關稅）的新聞，並**嚴格回傳 JSON 格式**（不要有多餘說明）。

JSON 欄位規定：
- "sentiment_score": 整數，範圍 -5 到 +5（-5 極度利空，0 中性，+5 極度利多）
- "key_risks": 字串陣列，最多 3 點核心風險摘要（繁體中文，每點簡潔明確）
- "affected_sectors": 字串陣列，受影響的台股/美股產業族群（繁體中文）

新聞清單：
{news_digest}
"""
    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=effective_key)
        last_exc: Optional[Exception] = None
        for model_name in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json"
                    ),
                )
                raw = getattr(response, "text", "") or ""
                data = json.loads(_strip_json_fences(raw))
                score = max(-5, min(5, int(round(float(data.get("sentiment_score", 0))))))
                risks = [str(r).strip() for r in data.get("key_risks", []) if str(r).strip()][:3]
                sectors = [
                    str(s).strip() for s in data.get("affected_sectors", []) if str(s).strip()
                ]
                result = SentimentAnalysisResult(
                    sentiment_score=score,
                    key_risks=risks or ["AI 未列舉特定風險，維持一般紀律觀察。"],
                    affected_sectors=sectors or ["半導體", "大盤權值"],
                    used_ai=True,
                    note=f"由 {model_name} 生成結構化 JSON 情緒分析",
                )
                cache.set(cache_key, asdict(result), ttl_seconds=1800)
                return result
            except Exception as model_exc:
                last_exc = model_exc
                err_txt = str(model_exc)
                retryable = any(
                    code in err_txt
                    for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE", "404")
                )
                if not retryable:
                    raise
        if last_exc is not None:
            raise last_exc
    except Exception as exc:
        return _rule_based_news_sentiment(
            news_items, note=f"Gemini API 呼叫失敗（{str(exc)[:80]}），已切換規則量化"
        )

    return _rule_based_news_sentiment(news_items)


def determine_risk_light(
    sentiment_score: int,
    sox_change_pct: Optional[float],
    upcoming_events: List[MacroEvent],
) -> tuple[str, str, str]:
    """依據情緒分數、隔夜費半跌幅與未來 3 天總經事件判定風險燈號。"""
    if sentiment_score <= -3 and sox_change_pct is not None and sox_change_pct < -2.0:
        return (
            "紅燈",
            "建議減碼防禦",
            f"消息面情緒分數達 {sentiment_score}（≤ -3），且隔夜費半重挫 {sox_change_pct:.2f}%（跌幅超過 2%），觸發防禦警戒。",
        )
    if upcoming_events:
        ev_names = "、".join(f"{e.event}({e.date})" for e in upcoming_events[:3])
        return (
            "黃燈",
            "建議控管倉位",
            f"未來 3 天內將迎來重大總經事件：{ev_names}，建議降低槓桿並控管部位風險。",
        )
    return (
        "綠燈",
        "正常觀察",
        "隔夜半導體與消息面情緒未達警戒門檻，且未來 3 天內無重大總經事件。",
    )


def calculate_tw_risk_light(
    sox_change_pct: float,       # 隔夜費半漲跌幅 (%)，例如 -4.69
    foreign_net_billion: float,  # 前一日外資買賣超 (億元)，賣超為負，例如 -501.0
    twd_change_pct: float,       # USD/TWD 漲跌幅 (%)，正值代表台幣貶值，例如 +0.42
    news_sentiment: float,       # LLM 情緒分數 (-5 到 +5)，例如 -3.5
    has_major_event_24h: bool = False  # 未來 24 小時內是否有 CPI / FOMC
) -> dict:
    # 1. 費半風險分 (30%)
    if sox_change_pct >= 1.5:
        s_sox = 10
    elif sox_change_pct >= -0.5:
        s_sox = 30
    elif sox_change_pct >= -2.0:
        s_sox = 60
    elif sox_change_pct >= -3.5:
        s_sox = 85
    else:
        s_sox = 100

    # 2. 外資籌碼風險分 (25%)
    if foreign_net_billion >= 100:
        s_foreign = 10
    elif foreign_net_billion >= -100:
        s_foreign = 35
    elif foreign_net_billion >= -250:
        s_foreign = 65
    elif foreign_net_billion >= -400:
        s_foreign = 85
    else:
        s_foreign = 100

    # 3. 新台幣匯率風險分 (20%)
    if twd_change_pct <= -0.20:
        s_fx = 15
    elif twd_change_pct <= 0.15:
        s_fx = 35
    elif twd_change_pct <= 0.35:
        s_fx = 70
    else:
        s_fx = 100

    # 4. 新聞情緒風險分 (25%)
    clamped_sentiment = max(-5.0, min(5.0, news_sentiment))
    s_news = ((5.0 - clamped_sentiment) / 10.0) * 100.0

    # 加權總分
    total_score = round(
        0.30 * s_sox + 0.25 * s_foreign + 0.20 * s_fx + 0.25 * s_news, 1
    )

    # 熔斷條件檢查
    circuit_breaker = (
        sox_change_pct <= -4.0
        or foreign_net_billion <= -450.0
        or (has_major_event_24h and news_sentiment <= -3.0)
    )

    # 燈號判定
    if circuit_breaker or total_score >= 65:
        light, action = "紅燈", "高度警戒：建議減碼高基期持股，總持股上限降至 30% 以下"
    elif total_score >= 40:
        light, action = "黃燈", "警戒防禦：停止新開倉，收緊移動停利，持股上限 50%~60%"
    else:
        light, action = "綠燈", "正常觀察：維持既有策略與倉位上限"

    return {
        "total_risk_score": total_score,
        "light": light,
        "circuit_breaker_triggered": circuit_breaker,
        "action": action,
        "breakdown": {
            "sox": s_sox,
            "foreign": s_foreign,
            "fx": s_fx,
            "news": round(s_news, 1),
        },
    }


def format_premarket_report(report: PreMarketRiskReport) -> str:
    """將盤前風險預警結果整理為簡短結構化繁體中文報告。"""
    icon = {"紅燈": "🔴", "黃燈": "🟡", "綠燈": "🟢"}.get(report.risk_light, "⚪")
    ov = report.overnight
    sox_str = (
        f"{ov.sox_close:,.2f} ({ov.sox_change_pct:+.2f}%)"
        if ov.sox_close is not None and ov.sox_change_pct is not None
        else "查無資料"
    )
    twd_str = (
        f"{ov.twd_close:.3f} ({ov.twd_change_pct:+.2f}%)"
        if ov.twd_close is not None and ov.twd_change_pct is not None
        else "查無資料"
    )
    foreign_str = (
        f"{ov.foreign_net_billion:+,.2f} 億元（資料日：{ov.foreign_date}）"
        if ov.foreign_net_billion is not None
        else "查無資料"
    )
    vix_str = (
        f"{ov.vix_close:.2f} ({ov.vix_change_pct:+.2f}%, 50MA: {ov.vix_ma50:.2f})"
        if ov.vix_close is not None and ov.vix_change_pct is not None and ov.vix_ma50 is not None
        else "查無資料"
    )
    fg_str = (
        f"{ov.fear_greed_score:.1f}（{ov.fear_greed_rating}）"
        if ov.fear_greed_score is not None
        else "暫無法取得"
    )
    extreme_md = "\n".join(
        f"- {sig}"
        for sig in evaluate_market_extreme_signal(ov.vix_close, ov.vix_ma50, ov.fear_greed_score)
    )
    bd = report.risk_breakdown
    bd_str = (
        f"費半(30%) `{bd.get('sox', 0)}` ｜ 外資(25%) `{bd.get('foreign', 0)}` ｜ 匯率(20%) `{bd.get('fx', 0)}` ｜ 新聞(25%) `{bd.get('news', 0)}`"
        if bd
        else "無"
    )
    cb_badge = "⚡ **已觸發熔斷機制**" if report.circuit_breaker_triggered else "未觸發熔斷"
    risks_md = "\n".join(f"- {r}" for r in report.sentiment.key_risks) or "- 無"
    sectors_str = "、".join(report.sentiment.affected_sectors) or "無"
    events_md = (
        "\n".join(
            f"- `{e.date}`（{e.days_until} 天後）**{e.event}**（重要度：{e.importance}）"
            for e in report.upcoming_events
        )
        or "- 未來 3 天內無重大總經事件"
    )

    return f"""### {icon} 今日盤前風險預警：{report.risk_light}（風險總分 `{report.risk_score:.1f} / 100`｜{cb_badge}）
- **行動方針**：{report.risk_action}
- **產出時間**：`{report.generated_at}` ｜ **判定依據**：{report.risk_reason}
- **四維度風險分拆解**：{bd_str}

#### 1. 隔夜與前日關鍵指標（報價日：`{ov.data_date}`）
- **費城半導體 (`^SOX`)**：`{sox_str}`
- **前一日外資買賣超**：`{foreign_str}`
- **美元兌台幣 (`TWD=X`)**：`{twd_str}`
- **CBOE 恐慌指數 (`^VIX`)**：`{vix_str}`
- **CNN 恐懼與貪婪指數**：`{fg_str}`

#### 市場極值參考
{extreme_md}

#### 2. 消息面情緒量化（24 小時篩選新聞 {len(report.news_items)} 則）
- **情緒分數**：`{report.sentiment.sentiment_score:+d} / 5`（{report.sentiment.note}）
- **受影響族群**：{sectors_str}
- **核心風險摘要**：
{risks_md}

#### 3. 未來 3 天總經行事曆檢查
{events_md}
"""


def run_daily_premarket_monitor(
    api_key: str = "",
    events_path: str = MACRO_EVENTS_PATH,
    hours: int = 24,
) -> PreMarketRiskReport:
    """執行每日盤前消息面與風險預警主流程。"""
    news_items = fetch_taiwan_finance_news(hours=hours, keywords=MONITOR_KEYWORDS)
    overnight = fetch_overnight_indicators()
    upcoming = check_upcoming_macro_events(days_ahead=3, events_path=events_path)
    sentiment = analyze_news_with_llm(news_items, api_key=api_key)

    has_major_24h = any(ev.days_until <= 1 for ev in upcoming)
    risk_res = calculate_tw_risk_light(
        sox_change_pct=overnight.sox_change_pct if overnight.sox_change_pct is not None else 0.0,
        foreign_net_billion=(
            overnight.foreign_net_billion if overnight.foreign_net_billion is not None else 0.0
        ),
        twd_change_pct=overnight.twd_change_pct if overnight.twd_change_pct is not None else 0.0,
        news_sentiment=float(sentiment.sentiment_score),
        has_major_event_24h=has_major_24h,
    )

    reason_parts = [f"四維度加權風險總分 {risk_res['total_risk_score']}/100"]
    if risk_res["circuit_breaker_triggered"]:
        cb_triggers = []
        if overnight.sox_change_pct is not None and overnight.sox_change_pct <= -4.0:
            cb_triggers.append(f"費半 {overnight.sox_change_pct:+.2f}% ≤ -4%")
        if overnight.foreign_net_billion is not None and overnight.foreign_net_billion <= -450.0:
            cb_triggers.append(f"外資賣超 {overnight.foreign_net_billion:+.1f} 億 ≤ -450 億")
        if has_major_24h and sentiment.sentiment_score <= -3:
            cb_triggers.append("24 小時內重大事件且情緒 ≤ -3")
        reason_parts.append("觸發熔斷（" + "、".join(cb_triggers) + "）")
    else:
        reason_parts.append("未觸發極端熔斷")
    if upcoming:
        reason_parts.append(f"未來 3 天內有 {len(upcoming)} 項重大總經事件")

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    report = PreMarketRiskReport(
        generated_at=generated_at,
        risk_light=risk_res["light"],
        risk_action=risk_res["action"],
        risk_reason="；".join(reason_parts),
        overnight=overnight,
        sentiment=sentiment,
        upcoming_events=upcoming,
        news_items=news_items,
        markdown_summary="",
        risk_score=risk_res["total_risk_score"],
        circuit_breaker_triggered=risk_res["circuit_breaker_triggered"],
        risk_breakdown=risk_res["breakdown"],
    )
    report.markdown_summary = format_premarket_report(report)
    return report


def export_to_google_sheets(
    report: PreMarketRiskReport,
    spreadsheet_id: str = "",
    worksheet_name: str = "盤前風險預警",
) -> Dict[str, Any]:
    """預留接口：整理為 Google Sheets 單列資料格式（後續可接 gspread 寫入）。"""
    row = [
        report.generated_at,
        report.risk_light,
        report.risk_score,
        report.circuit_breaker_triggered,
        report.risk_action,
        report.sentiment.sentiment_score,
        report.overnight.sox_change_pct,
        report.overnight.foreign_net_billion,
        report.overnight.twd_change_pct,
        " | ".join(report.sentiment.key_risks),
        ", ".join(report.sentiment.affected_sectors),
        ", ".join(f"{e.date}:{e.event}" for e in report.upcoming_events),
    ]
    # 後續串接範例：
    # import gspread
    # gc = gspread.service_account(filename="service_account.json")
    # gc.open_by_key(spreadsheet_id).worksheet(worksheet_name).append_row(row)
    return {
        "status": "ready" if spreadsheet_id else "dry_run",
        "spreadsheet_id": spreadsheet_id,
        "worksheet": worksheet_name,
        "row": row,
    }


def send_webhook_notification(
    report: PreMarketRiskReport,
    webhook_url: str = "",
    channel: str = "generic",
) -> bool:
    """預留接口：透過 Webhook（Slack / Discord / Line / 自訂服務）推播盤前報告。"""
    target_url = webhook_url.strip()
    if not target_url:
        return False

    if channel == "discord":
        payload = {"content": report.markdown_summary[:1900]}
    elif channel == "slack":
        payload = {"text": report.markdown_summary}
    else:
        payload = {
            "risk_light": report.risk_light,
            "risk_action": report.risk_action,
            "sentiment_score": report.sentiment.sentiment_score,
            "summary": report.markdown_summary,
            "data": report.to_dict(),
        }

    try:
        resp = requests.post(target_url, json=payload, timeout=10)
        return 200 <= resp.status_code < 300
    except Exception:
        return False


def main() -> None:
    """CLI 執行入口。"""
    parser = argparse.ArgumentParser(description="執行台股盤前消息面與風險預警掃描")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式輸出完整報告")
    args = parser.parse_args()

    report = run_daily_premarket_monitor()
    if args.json:
        print(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
    else:
        print(report.markdown_summary)


if __name__ == "__main__":
    main()
