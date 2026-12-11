"""策略回測與勝率驗證引擎（無未來函數、內扣真實台/美股交易成本）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd

from src.technical import compute_indicators


STRATEGY_OPTIONS = [
    "溫斯坦第二階段趨勢策略",
    "均線突破 2:1 盈虧比策略",
    "RSI 超賣反彈策略",
]


@dataclass
class BacktestResult:
    """回測績效統計與淨值曲線結果。"""

    strategy_name: str
    initial_capital: float
    final_equity: float
    total_return_pct: float
    buy_hold_return_pct: float
    annualized_return_pct: float
    win_rate_pct: float
    profit_factor: float
    sharpe_ratio: float
    max_drawdown_pct: float
    total_trades: int
    avg_win_pct: float
    avg_loss_pct: float
    equity_curve: pd.DataFrame
    trades: List[Dict]


def _get_fee_rates(market: str) -> tuple[float, float]:
    """回傳 (買進手續費率, 賣出手續費含稅率)。"""
    if market == "TW":
        return 0.001425, 0.001425 + 0.003
    return 0.0005, 0.0005


def run_backtest(
    df: pd.DataFrame,
    strategy_name: str,
    initial_capital: float = 1_000_000.0,
    market: str = "TW",
) -> BacktestResult:
    """在歷史 OHLCV 資料上執行策略回測（以第 i-1 日收盤指標決定第 i 日開盤成交）。"""
    if df.empty or len(df) < 10:
        empty_curve = pd.DataFrame(
            {"Strategy_Equity": [initial_capital], "BuyHold_Equity": [initial_capital]}
        )
        return BacktestResult(
            strategy_name=strategy_name,
            initial_capital=initial_capital,
            final_equity=initial_capital,
            total_return_pct=0.0,
            buy_hold_return_pct=0.0,
            annualized_return_pct=0.0,
            win_rate_pct=0.0,
            profit_factor=0.0,
            sharpe_ratio=0.0,
            max_drawdown_pct=0.0,
            total_trades=0,
            avg_win_pct=0.0,
            avg_loss_pct=0.0,
            equity_curve=empty_curve,
            trades=[],
        )

    ind = compute_indicators(df)
    ind["SMA_150_Slope"] = ind["SMA_150"].diff(5).fillna(0.0)
    buy_fee, sell_fee = _get_fee_rates(market)

    cash = float(initial_capital)
    shares = 0.0
    entry_price = 0.0
    entry_date = ""
    stop_price = 0.0
    take_profit_price = 0.0

    equity_records: List[Dict] = []
    trades: List[Dict] = []

    first_close = float(ind["Close"].iloc[0])
    for i in range(len(ind)):
        row = ind.iloc[i]
        date_str = ind.index[i].strftime("%Y-%m-%d")
        open_p = float(row["Open"]) if float(row["Open"]) > 0 else float(row["Close"])
        close_p = float(row["Close"])

        if i >= 1:
            prev = ind.iloc[i - 1]
            p_close = float(prev["Close"])
            p_sma20 = float(prev["SMA_20"])
            p_sma50 = float(prev["SMA_50"])
            p_sma150 = float(prev["SMA_150"])
            p_slope150 = float(prev["SMA_150_Slope"])
            p_rsi = float(prev["RSI_14"])
            p_vol_ratio = float(prev["Vol_Ratio"])
            p_atr = float(prev["ATR_14"]) if float(prev["ATR_14"]) > 0 else p_close * 0.02

            # 出場判斷（依昨日收盤指標或觸及預設停損停利，於今日開盤成交）
            if shares > 0:
                exit_reason = ""
                if p_close <= stop_price:
                    exit_reason = "觸及 2×ATR 停損"
                elif strategy_name == "溫斯坦第二階段趨勢策略" and p_close < p_sma50:
                    exit_reason = "跌破 50MA 趨勢線"
                elif strategy_name == "均線突破 2:1 盈虧比策略" and p_close >= take_profit_price:
                    exit_reason = "達 4×ATR (2:1) 停利目標"
                elif strategy_name == "RSI 超賣反彈策略" and p_rsi >= 65.0:
                    exit_reason = "RSI ≥ 65 獲利了結"

                if exit_reason:
                    gross = shares * open_p
                    net_proceeds = gross * (1.0 - sell_fee)
                    ret_pct = ((open_p * (1.0 - sell_fee)) / (entry_price * (1.0 + buy_fee)) - 1.0) * 100.0
                    cash += net_proceeds
                    trades.append(
                        {
                            "進場日期": entry_date,
                            "進場價": round(entry_price, 2),
                            "出場日期": date_str,
                            "出場價": round(open_p, 2),
                            "報酬率(%)": round(ret_pct, 2),
                            "出場原因": exit_reason,
                        }
                    )
                    shares = 0.0
                    entry_price = 0.0

            # 進場判斷
            if shares == 0.0 and i >= 20:
                enter_signal = False
                if strategy_name == "溫斯坦第二階段趨勢策略":
                    enter_signal = p_close > p_sma50 and p_close > p_sma150 and p_slope150 > 0
                elif strategy_name == "均線突破 2:1 盈虧比策略":
                    enter_signal = p_close > p_sma20 and p_vol_ratio >= 1.2
                elif strategy_name == "RSI 超賣反彈策略":
                    enter_signal = p_rsi <= 30.0

                if enter_signal and open_p > 0:
                    invest_cash = cash * 0.99
                    shares = invest_cash / (open_p * (1.0 + buy_fee))
                    cash -= shares * open_p * (1.0 + buy_fee)
                    entry_price = open_p
                    entry_date = date_str
                    stop_price = max(0.01, open_p - 2.0 * p_atr)
                    take_profit_price = open_p + 4.0 * p_atr

        strategy_eq = cash + shares * close_p
        bh_eq = initial_capital * (close_p / first_close) if first_close > 0 else initial_capital
        equity_records.append(
            {
                "Date": ind.index[i],
                "Strategy_Equity": strategy_eq,
                "BuyHold_Equity": bh_eq,
            }
        )

    # 若期末仍有未平倉部位，依最後收盤價結算計入績效統計
    if shares > 0:
        last_close = float(ind["Close"].iloc[-1])
        ret_pct = ((last_close * (1.0 - sell_fee)) / (entry_price * (1.0 + buy_fee)) - 1.0) * 100.0
        trades.append(
            {
                "進場日期": entry_date,
                "進場價": round(entry_price, 2),
                "出場日期": f"{ind.index[-1].strftime('%Y-%m-%d')} (期末持倉)",
                "出場價": round(last_close, 2),
                "報酬率(%)": round(ret_pct, 2),
                "出場原因": "期末按收盤價結算",
            }
        )

    eq_df = pd.DataFrame(equity_records).set_index("Date")
    final_equity = float(eq_df["Strategy_Equity"].iloc[-1])
    total_ret = (final_equity / initial_capital - 1.0) * 100.0
    bh_ret = (float(eq_df["BuyHold_Equity"].iloc[-1]) / initial_capital - 1.0) * 100.0

    days_span = max(1, (eq_df.index[-1] - eq_df.index[0]).days)
    years = days_span / 365.25
    ann_ret = ((final_equity / initial_capital) ** (1.0 / years) - 1.0) * 100.0 if years > 0 and final_equity > 0 else 0.0

    daily_rets = eq_df["Strategy_Equity"].pct_change().dropna()
    std = float(daily_rets.std()) if not daily_rets.empty else 0.0
    sharpe = (float(daily_rets.mean()) / std * np.sqrt(252)) if std > 1e-9 else 0.0

    rolling_max = eq_df["Strategy_Equity"].cummax()
    drawdown = (eq_df["Strategy_Equity"] / rolling_max - 1.0) * 100.0
    max_dd = float(drawdown.min())

    wins = [t["報酬率(%)"] for t in trades if t["報酬率(%)"] > 0]
    losses = [t["報酬率(%)"] for t in trades if t["報酬率(%)"] <= 0]
    win_rate = (len(wins) / len(trades) * 100.0) if trades else 0.0
    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    return BacktestResult(
        strategy_name=strategy_name,
        initial_capital=initial_capital,
        final_equity=round(final_equity, 2),
        total_return_pct=round(total_ret, 2),
        buy_hold_return_pct=round(bh_ret, 2),
        annualized_return_pct=round(ann_ret, 2),
        win_rate_pct=round(win_rate, 2),
        profit_factor=round(profit_factor, 2),
        sharpe_ratio=round(float(sharpe), 2),
        max_drawdown_pct=round(max_dd, 2),
        total_trades=len(trades),
        avg_win_pct=round(float(np.mean(wins)), 2) if wins else 0.0,
        avg_loss_pct=round(float(np.mean(losses)), 2) if losses else 0.0,
        equity_curve=eq_df,
        trades=trades,
    )
