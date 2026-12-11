"""技術指標計算與線圖型態訊號分析模組。"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd


@dataclass
class TechnicalResult:
    """封裝加上指標後的 DataFrame 與量化技術面評分。"""

    df: pd.DataFrame
    score: float  # 0 ~ 100
    signals: List[Dict[str, str]]
    support_20d: float
    resistance_20d: float
    latest_close: float
    atr_14: float
    weinstein_stage: str = ""
    ma_trend_regime: str = ""
    price_structure: str = ""
    key_swing_low: float = 0.0
    key_swing_high: float = 0.0


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """為 OHLCV DataFrame 計算常用技術指標（純 pandas/numpy 實作）。"""
    out = df.copy()
    close = out["Close"]
    high = out["High"]
    low = out["Low"]
    volume = out["Volume"]

    # 移動平均線（含溫斯坦 50MA / 150MA / 200MA）
    for window in (5, 10, 20, 50, 60, 150, 200):
        out[f"SMA_{window}"] = close.rolling(window=window, min_periods=1).mean()

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    out["MACD"] = ema12 - ema26
    out["MACD_Signal"] = out["MACD"].ewm(span=9, adjust=False).mean()
    out["MACD_Hist"] = out["MACD"] - out["MACD_Signal"]

    # RSI (14)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["RSI_14"] = (100 - (100 / (1 + rs))).fillna(50.0)

    # 布林通道 (20, 2)
    bb_mid = close.rolling(window=20, min_periods=1).mean()
    bb_std = close.rolling(window=20, min_periods=1).std().fillna(0.0)
    out["BB_Middle"] = bb_mid
    out["BB_Upper"] = bb_mid + 2 * bb_std
    out["BB_Lower"] = bb_mid - 2 * bb_std

    # ATR (14) 用於波動度與停損計算
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["ATR_14"] = tr.rolling(window=14, min_periods=1).mean()

    # 成交量均線與量比（5日攻擊量與20日均量）
    out["Vol_MA5"] = volume.rolling(window=5, min_periods=1).mean()
    out["Vol_Ratio_5"] = (volume / out["Vol_MA5"].replace(0, np.nan)).fillna(1.0)
    out["Vol_MA20"] = volume.rolling(window=20, min_periods=1).mean()
    out["Vol_Ratio"] = (volume / out["Vol_MA20"].replace(0, np.nan)).fillna(1.0)

    return out


def _analyze_weinstein_and_structure(enriched: pd.DataFrame) -> Dict:
    """判定溫斯坦四階段循環、長均線大勢與 HH/HL 價格結構。"""
    latest = enriched.iloc[-1]
    close = float(latest["Close"])
    sma50 = float(latest["SMA_50"])
    sma150 = float(latest["SMA_150"])
    sma200 = float(latest["SMA_200"])

    # 計算均線斜率（近 10 日變化率）
    lookback = min(10, len(enriched) - 1)
    sma50_prev = float(enriched["SMA_50"].iloc[-1 - lookback])
    sma150_prev = float(enriched["SMA_150"].iloc[-1 - lookback])
    sma200_prev = float(enriched["SMA_200"].iloc[-1 - lookback])
    slope50 = (sma50 - sma50_prev) / sma50_prev if sma50_prev else 0.0
    slope150 = (sma150 - sma150_prev) / sma150_prev if sma150_prev else 0.0
    slope200 = (sma200 - sma200_prev) / sma200_prev if sma200_prev else 0.0

    # 1. 均線大勢定方向
    if close > sma150 > sma200 and slope150 >= 0 and slope200 >= 0:
        ma_regime = "長多架構（150MA 與 200MA 多頭排列向上）"
    elif sma150 > sma200 and close < sma50 and slope200 >= 0:
        ma_regime = "長多中段整理（150/200MA 仍向上，短線回測支撐）"
    elif abs(slope50) < 0.008 and close >= min(sma50, sma150) * 0.96 and close <= max(sma50, sma150) * 1.04:
        ma_regime = "無趨勢拉鋸（50MA 走平糾結，區間震盪）"
    elif close < sma50 and sma50 < sma150 and slope50 < 0:
        ma_regime = "空頭排列（中長線均線下彎壓制）"
    else:
        ma_regime = "均線過渡期（多空力道轉換中）"

    # 2. 前高前低結構（比較近 20 日與前 20~40 日區間）
    recent_20 = enriched.tail(20)
    prev_20 = enriched.iloc[-40:-20] if len(enriched) >= 40 else enriched.head(max(1, len(enriched) - 20))
    r_high = float(recent_20["High"].max())
    r_low = float(recent_20["Low"].min())
    p_high = float(prev_20["High"].max())
    p_low = float(prev_20["Low"].min())

    if r_high >= p_high and r_low >= p_low:
        structure = "HH + HL（一底比一底高，多頭推升結構）"
    elif r_high < p_high and r_low < p_low:
        structure = "LH + LL（頭低底低，空頭下行結構）"
    elif r_high >= p_high and r_low < p_low:
        structure = "擴張震盪（洗盤劇烈，留意假突破風險）"
    else:
        structure = "收斂整理（LH + HL 箱型壓縮）"

    # 3. 溫斯坦四階段定位
    if close > sma150 and slope150 > 0.002 and r_low >= p_low * 0.99:
        stage = "第二階段（主升/上升期）"
    elif close < sma150 and slope50 < -0.005 and r_low < p_low:
        stage = "第四階段（下跌期）"
    elif close >= sma150 * 0.97 and abs(slope150) <= 0.005 and r_high >= p_high * 0.98 and close < sma50:
        stage = "第三階段（做頭/大區間洗盤）"
    elif abs(slope150) <= 0.005 and abs(slope50) <= 0.01:
        stage = "第一階段（築底期）"
    elif close > sma50 and close > sma150:
        stage = "第二階段（上升推升期）"
    else:
        stage = "第三階段（高檔震盪或轉折觀察期）"

    return {
        "stage": stage,
        "ma_regime": ma_regime,
        "structure": structure,
        "swing_low": r_low,
        "swing_high": r_high,
    }


def analyze_technicals(df: pd.DataFrame) -> TechnicalResult:
    """根據最新技術指標產出訊號清單與 0~100 技術面評分。"""
    enriched = compute_indicators(df)
    latest = enriched.iloc[-1]
    prev = enriched.iloc[-2] if len(enriched) >= 2 else latest

    score = 50.0
    signals: List[Dict[str, str]] = []

    close = float(latest["Close"])
    sma5 = float(latest["SMA_5"])
    sma20 = float(latest["SMA_20"])
    sma60 = float(latest["SMA_60"])
    sma200 = float(latest["SMA_200"])

    # 1. 均線排列
    if close > sma5 > sma20 > sma60:
        score += 18
        signals.append({"項目": "均線趨勢", "狀態": "偏多", "說明": "短中長期均線呈多頭排列，趨勢強勁"})
    elif close > sma20:
        score += 8
        signals.append({"項目": "均線趨勢", "狀態": "偏多", "說明": "股價站上月線 (20MA)，短期趨勢偏多"})
    elif close < sma20 < sma60:
        score -= 15
        signals.append({"項目": "均線趨勢", "狀態": "偏空", "說明": "股價跌破月線與季線，空方壓抑明顯"})
    else:
        signals.append({"項目": "均線趨勢", "狀態": "中性", "說明": "均線糾結或處於整理區間"})

    # 長期年線參考
    if close > sma200:
        score += 5
        signals.append({"項目": "年線位階", "狀態": "偏多", "說明": "股價位於年線 (200MA) 之上，長線多頭架構"})
    else:
        score -= 5
        signals.append({"項目": "年線位階", "狀態": "偏空", "說明": "股價位於年線 (200MA) 之下，長線尚未轉強"})

    # 2. MACD 動能
    macd_hist = float(latest["MACD_Hist"])
    prev_hist = float(prev["MACD_Hist"])
    if macd_hist > 0 and prev_hist <= 0:
        score += 12
        signals.append({"項目": "MACD 指標", "狀態": "偏多", "說明": "MACD 柱狀體由負轉正（黃金交叉）"})
    elif macd_hist < 0 and prev_hist >= 0:
        score -= 12
        signals.append({"項目": "MACD 指標", "狀態": "偏空", "說明": "MACD 柱狀體由正轉負（死亡交叉）"})
    elif macd_hist > 0:
        score += 5
        signals.append({"項目": "MACD 指標", "狀態": "偏多", "說明": "MACD 維持零軸以上多方動能"})
    else:
        score -= 5
        signals.append({"項目": "MACD 指標", "狀態": "偏空", "說明": "MACD 柱狀體為負，動能偏弱"})

    # 3. RSI 超買超賣
    rsi = float(latest["RSI_14"])
    if rsi >= 75:
        score -= 6
        signals.append({"項目": "RSI (14)", "狀態": "警示", "說明": f"RSI 達 {rsi:.1f}，短線進入過熱超買區，留意追高風險"})
    elif 50 <= rsi < 75:
        score += 8
        signals.append({"項目": "RSI (14)", "狀態": "偏多", "說明": f"RSI 為 {rsi:.1f}，處於健康多方強勢區"})
    elif rsi <= 25:
        score += 6
        signals.append({"項目": "RSI (14)", "狀態": "觀察", "說明": f"RSI 降至 {rsi:.1f} 超賣區，留意跌深反彈契機"})
    else:
        score -= 6
        signals.append({"項目": "RSI (14)", "狀態": "偏空", "說明": f"RSI 為 {rsi:.1f}，動能偏向弱勢"})

    # 4. 量能變化
    vol_ratio = float(latest["Vol_Ratio"])
    price_chg = (close - float(prev["Close"])) / float(prev["Close"]) if float(prev["Close"]) else 0.0
    if vol_ratio >= 1.5 and price_chg > 0:
        score += 8
        signals.append({"項目": "量價配合", "狀態": "偏多", "說明": f"成交量為 20 日均量 {vol_ratio:.1f} 倍且收紅，價漲量增"})
    elif vol_ratio >= 1.5 and price_chg < 0:
        score -= 8
        signals.append({"項目": "量價配合", "狀態": "偏空", "說明": f"爆量下跌（均量 {vol_ratio:.1f} 倍），留意獲利了結賣壓"})
    else:
        signals.append({"項目": "量價配合", "狀態": "中性", "說明": f"量能溫和（20 日均量 {vol_ratio:.1f} 倍）"})

    recent_20 = enriched.tail(20)
    support_20d = float(recent_20["Low"].min())
    resistance_20d = float(recent_20["High"].max())
    atr_14 = float(latest["ATR_14"])
    ws = _analyze_weinstein_and_structure(enriched)

    clamped_score = max(0.0, min(100.0, round(score, 1)))
    return TechnicalResult(
        df=enriched,
        score=clamped_score,
        signals=signals,
        support_20d=support_20d,
        resistance_20d=resistance_20d,
        latest_close=close,
        atr_14=atr_14,
        weinstein_stage=ws["stage"],
        ma_trend_regime=ws["ma_regime"],
        price_structure=ws["structure"],
        key_swing_low=ws["swing_low"],
        key_swing_high=ws["swing_high"],
    )
