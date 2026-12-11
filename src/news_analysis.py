"""新聞與消息面整理分析模組（支援 Google News RSS 與關鍵字情緒評分）。"""

from dataclasses import dataclass
from typing import List
from urllib.parse import quote_plus

import feedparser
import yfinance as yf

from src.cache import cache
from src.config import NEGATIVE_KEYWORDS, POSITIVE_KEYWORDS


@dataclass
class NewsItem:
    """單則新聞結構化資料。"""

    title: str
    link: str
    published: str
    source: str
    sentiment_label: str  # "利多" | "利空" | "中性"
    sentiment_score: float  # -1.0 ~ +1.0


@dataclass
class NewsSummary:
    """個股消息面彙整結果。"""

    items: List[NewsItem]
    overall_score: float  # 0 ~ 100
    sentiment_label: str
    pos_count: int
    neg_count: int
    neutral_count: int


def _score_text(text: str) -> tuple[float, str]:
    """依據中英文財經關鍵字計算單則新聞情緒分數。"""
    lowered = text.lower()
    pos_hits = sum(1 for kw in POSITIVE_KEYWORDS if kw in lowered)
    neg_hits = sum(1 for kw in NEGATIVE_KEYWORDS if kw in lowered)
    raw = pos_hits - neg_hits
    if raw > 0:
        return min(1.0, 0.35 * raw), "利多"
    if raw < 0:
        return max(-1.0, 0.35 * raw), "利空"
    return 0.0, "中性"


def _fetch_google_news_rss(query: str, is_tw: bool, limit: int = 12) -> List[dict]:
    """從 Google News RSS 抓取近期相關新聞。"""
    hl = "zh-TW" if is_tw else "en-US"
    gl = "TW" if is_tw else "US"
    ceid = "TW:zh-Hant" if is_tw else "US:en"
    encoded = quote_plus(query)
    url = f"https://news.google.com/rss/search?q={encoded}&hl={hl}&gl={gl}&ceid={ceid}"

    try:
        feed = feedparser.parse(url)
        results = []
        for entry in feed.entries[:limit]:
            source_obj = entry.get("source")
            source_name = source_obj.get("title", "Google News") if isinstance(source_obj, dict) else "Google News"
            results.append(
                {
                    "title": entry.get("title", "").strip(),
                    "link": entry.get("link", ""),
                    "published": entry.get("published", ""),
                    "source": source_name,
                }
            )
        return results
    except Exception:
        return []


def _fetch_yfinance_news(symbol: str, limit: int = 8) -> List[dict]:
    """從 yfinance 抓取英文新聞作為補充。"""
    try:
        raw_news = yf.Ticker(symbol).news or []
        results = []
        for item in raw_news[:limit]:
            content = item.get("content", item)
            title = content.get("title") or item.get("title") or ""
            if not title:
                continue
            link = ""
            if isinstance(content.get("canonicalUrl"), dict):
                link = content["canonicalUrl"].get("url", "")
            else:
                link = item.get("link", "")
            provider = content.get("provider", {})
            source = provider.get("displayName", "Yahoo Finance") if isinstance(provider, dict) else "Yahoo Finance"
            pub_date = content.get("pubDate", "")
            results.append(
                {
                    "title": title.strip(),
                    "link": link,
                    "published": pub_date,
                    "source": source,
                }
            )
        return results
    except Exception:
        return []


def fetch_and_analyze_news(symbol: str, company_name: str, market: str) -> NewsSummary:
    """抓取並整合個股消息面，回傳結構化情緒評分。"""
    cache_key = f"news:{symbol}"
    cached = cache.get(cache_key)
    if cached is None:
        is_tw = market == "TW"
        upper_sym = symbol.upper()
        if upper_sym == "^TWII":
            query = "台股 加權指數 大盤"
        elif upper_sym == "^TWOII":
            query = "台股 櫃買指數 OTC"
        elif upper_sym.startswith("^"):
            query = f"{company_name} stock market"
        else:
            base_code = symbol.replace(".TW", "").replace(".TWO", "")
            query = f"{base_code} 股票" if is_tw else f"{symbol} {company_name} stock"

        raw_items = _fetch_google_news_rss(query, is_tw=is_tw, limit=12)
        if not is_tw or len(raw_items) < 5:
            raw_items.extend(_fetch_yfinance_news(symbol, limit=8))

        # 依標題去重
        seen = set()
        deduped = []
        for item in raw_items:
            t = item["title"]
            if t and t not in seen:
                seen.add(t)
                deduped.append(item)

        cache.set(cache_key, deduped, ttl_seconds=1800)
    else:
        deduped = cached

    analyzed: List[NewsItem] = []
    pos_count = 0
    neg_count = 0
    neutral_count = 0

    for item in deduped[:15]:
        sc, label = _score_text(item["title"])
        if label == "利多":
            pos_count += 1
        elif label == "利空":
            neg_count += 1
        else:
            neutral_count += 1

        analyzed.append(
            NewsItem(
                title=item["title"],
                link=item["link"],
                published=item["published"],
                source=item["source"],
                sentiment_label=label,
                sentiment_score=sc,
            )
        )

    if analyzed:
        avg_sent = sum(i.sentiment_score for i in analyzed) / len(analyzed)
        overall_score = max(0.0, min(100.0, round(50.0 + avg_sent * 50.0, 1)))
    else:
        overall_score = 50.0

    if overall_score >= 60:
        sentiment_label = "消息面偏多"
    elif overall_score <= 40:
        sentiment_label = "消息面偏空"
    else:
        sentiment_label = "消息面中性"

    return NewsSummary(
        items=analyzed,
        overall_score=overall_score,
        sentiment_label=sentiment_label,
        pos_count=pos_count,
        neg_count=neg_count,
        neutral_count=neutral_count,
    )
