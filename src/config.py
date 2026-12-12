"""系統全域設定、預設追蹤清單與評分權重參數。"""

import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
CACHE_DB_PATH = os.path.join(DATA_DIR, "cache.db")

DEFAULT_WATCHLIST = {
    "大盤指數": ["^TWII", "^TWOII", "^GSPC", "^SOX"],
    "台股範例": ["2330.TW", "2317.TW", "2454.TW", "0050.TW"],
    "美股範例": ["NVDA", "AAPL", "MSFT", "TSLA"],
}

# 1~4 週潛力股海選與換股比對候選池
SCANNER_UNIVERSE = {
    "台股主流精選": [
        "2330.TW", "2317.TW", "2454.TW", "2308.TW",
        "2382.TW", "3231.TW", "2376.TW", "3017.TW",
        "2303.TW", "3711.TW", "2603.TW", "2609.TW",
        "2881.TW", "2882.TW", "2891.TW", "0050.TW",
    ],
    "美股主流精選": [
        "NVDA", "AAPL", "MSFT", "TSM",
        "AVGO", "AMD", "META", "AMZN",
        "GOOGL", "TSLA", "PLTR", "QQQ",
    ],
}

TW_INDEX_SYMBOLS = {"^TWII", "^TWOII"}

INDEX_DISPLAY_NAMES = {
    "^TWII": "台灣加權指數（台指大盤）",
    "^TWOII": "台灣櫃買指數 (OTC)",
    "^GSPC": "S&P 500 標普500指數",
    "^IXIC": "NASDAQ 那斯達克指數",
    "^SOX": "費城半導體指數",
    "^DJI": "道瓊工業指數",
}

SYMBOL_ALIASES = {
    "大盤": "^TWII",
    "台指": "^TWII",
    "台股大盤": "^TWII",
    "加權": "^TWII",
    "加權指數": "^TWII",
    "台指大盤": "^TWII",
    "TWII": "^TWII",
    "TAIEX": "^TWII",
    "櫃買": "^TWOII",
    "櫃買指數": "^TWOII",
    "OTC": "^TWOII",
    "TWOII": "^TWOII",
    "標普": "^GSPC",
    "標普500": "^GSPC",
    "SP500": "^GSPC",
    "GSPC": "^GSPC",
    "那指": "^IXIC",
    "納指": "^IXIC",
    "NASDAQ": "^IXIC",
    "IXIC": "^IXIC",
    "費半": "^SOX",
    "SOX": "^SOX",
    "道瓊": "^DJI",
    "DJI": "^DJI",
}

# 美股名人 / 機構 13F 追蹤清單（SEC CIK 編號）
FAMOUS_INVESTORS_13F = [
    {
        "name": "華倫・巴菲特 (Berkshire Hathaway)",
        "cik": "0001067983",
        "style": "價值投資 / 長線護城河",
    },
    {
        "name": "比爾・艾克曼 (Pershing Square)",
        "cik": "0001336528",
        "style": "集中持股 / 積極型價值投資",
    },
    {
        "name": "麥可・貝瑞 (Scion Asset Management)",
        "cik": "0001649339",
        "style": "逆向投資 / 深度價值",
    },
    {
        "name": "大衛・泰珀 (Appaloosa Management)",
        "cik": "0001656456",
        "style": "總經驅動 / 困境與成長股",
    },
]

# SEC 官方規範要求提供明確的 User-Agent
SEC_USER_AGENT = os.getenv(
    "SEC_USER_AGENT", "StockAnalyzerTW/1.0 (research@example.com)"
)

# 新聞情緒關鍵字（無 AI API 時的備援規則評分）
POSITIVE_KEYWORDS = [
    "利多", "創高", "新高", "成長", "優於預期", "調升", "買進", "受惠", "突破",
    "大漲", "擴產", "訂單", "獲利", "強勁", "盈餘", "配息", "回購",
    "beat", "upgrade", "surge", "record", "growth", "bullish", "outperform",
    "profit", "rally", "strong", "boost", "partnership", "ai demand",
]

NEGATIVE_KEYWORDS = [
    "利空", "下跌", "下修", "不如預期", "虧損", "裁員", "調查", "罰款", "風險",
    "大跌", "破底", "降評", "賣出", "衰退", "萎縮", "延遲", "違約",
    "miss", "downgrade", "plunge", "loss", "bearish", "layoff", "lawsuit",
    "investigation", "weak", "cut", "decline", "warning", "tariff",
]
