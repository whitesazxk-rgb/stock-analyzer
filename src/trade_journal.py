"""實戰交易日誌與自動復盤統計模組（SQLite 持久化）。"""

from __future__ import annotations

from datetime import datetime
import os
import sqlite3
from typing import Any, Dict, List

from src.config import DATA_DIR
from src.market_data import detect_market, normalize_symbol


JOURNAL_DB_PATH = os.path.join(DATA_DIR, "trade_journal.db")


def init_journal_db(db_path: str = JOURNAL_DB_PATH) -> None:
    """初始化交易日誌 SQLite 資料表。"""
    os.makedirs(os.path.dirname(db_path) or DATA_DIR, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS trades (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    symbol TEXT NOT NULL,
                    mode TEXT NOT NULL,
                    shares INTEGER NOT NULL,
                    entry_price REAL NOT NULL,
                    exit_price REAL NOT NULL,
                    pnl_amount REAL NOT NULL,
                    pnl_pct REAL NOT NULL,
                    risk_light TEXT NOT NULL,
                    entry_date TEXT NOT NULL,
                    exit_date TEXT NOT NULL,
                    followed_gate INTEGER NOT NULL,
                    note TEXT DEFAULT '',
                    created_at TEXT NOT NULL
                )
                """
            )
    finally:
        conn.close()


def _calc_net_pnl(
    symbol: str, shares: int, entry_price: float, exit_price: float
) -> tuple[float, float]:
    """依台股／美股真實手續費與證交稅計算實戰淨損益金額與報酬率 (%)。"""
    market = detect_market(symbol)
    if market == "TW":
        buy_fee, sell_fee = 0.001425, 0.001425 + 0.003
    else:
        buy_fee, sell_fee = 0.0005, 0.0005

    cost_total = shares * entry_price * (1.0 + buy_fee)
    net_proceeds = shares * exit_price * (1.0 - sell_fee)
    pnl_amount = round(net_proceeds - cost_total, 2)
    pnl_pct = round((pnl_amount / cost_total) * 100.0, 2) if cost_total > 0 else 0.0
    return pnl_amount, pnl_pct


def log_closed_trade(
    symbol: str,
    shares: int,
    entry_price: float,
    exit_price: float,
    entry_date: str,
    exit_date: str,
    mode: str = "存股模式",
    risk_light: str = "綠燈",
    followed_gate: bool = True,
    note: str = "",
    db_path: str = JOURNAL_DB_PATH,
) -> int:
    """登錄一筆已結案交易並自動計算淨損益，回傳新增紀錄 ID。"""
    init_journal_db(db_path)
    candidates = normalize_symbol(symbol)
    canon = candidates[0] if candidates else symbol.strip().upper()
    pnl_amount, pnl_pct = _calc_net_pnl(canon, int(shares), float(entry_price), float(exit_price))
    created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    conn = sqlite3.connect(db_path)
    try:
        with conn:
            cur = conn.execute(
                """
                INSERT INTO trades (
                    symbol, mode, shares, entry_price, exit_price,
                    pnl_amount, pnl_pct, risk_light, entry_date, exit_date,
                    followed_gate, note, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canon,
                    mode,
                    int(shares),
                    round(float(entry_price), 2),
                    round(float(exit_price), 2),
                    pnl_amount,
                    pnl_pct,
                    risk_light,
                    entry_date.strip(),
                    exit_date.strip(),
                    1 if followed_gate else 0,
                    note.strip(),
                    created_at,
                ),
            )
            return int(cur.lastrowid or 0)
    finally:
        conn.close()


def list_trades(db_path: str = JOURNAL_DB_PATH) -> List[Dict[str, Any]]:
    """查詢所有已結案實戰交易紀錄（由新到舊）。"""
    init_journal_db(db_path)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            "SELECT * FROM trades ORDER BY exit_date DESC, id DESC"
        ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "代碼": r["symbol"],
                "模式": r["mode"],
                "股數": int(r["shares"]),
                "進場價": float(r["entry_price"]),
                "出場價": float(r["exit_price"]),
                "淨損益": float(r["pnl_amount"]),
                "報酬率(%)": float(r["pnl_pct"]),
                "進場燈號": r["risk_light"],
                "進場日": r["entry_date"],
                "出場日": r["exit_date"],
                "遵守閘門": bool(r["followed_gate"]),
                "心得備註": r["note"] or "",
            }
            for r in rows
        ]
    finally:
        conn.close()


def delete_trade(trade_id: int, db_path: str = JOURNAL_DB_PATH) -> None:
    """刪除指定 ID 的交易紀錄。"""
    init_journal_db(db_path)
    conn = sqlite3.connect(db_path)
    try:
        with conn:
            conn.execute("DELETE FROM trades WHERE id = ?", (int(trade_id),))
    finally:
        conn.close()


def _summarize_group(rows: List[Dict[str, Any]], label_key: str, group_val: str) -> Dict[str, Any]:
    total = len(rows)
    wins = [r for r in rows if r["淨損益"] > 0]
    win_rate = round(len(wins) / total * 100.0, 1) if total > 0 else 0.0
    net_pnl = round(sum(r["淨損益"] for r in rows), 2)
    avg_ret = round(sum(r["報酬率(%)"] for r in rows) / total, 2) if total > 0 else 0.0
    return {
        label_key: group_val,
        "交易筆數": total,
        "勝率(%)": win_rate,
        "平均報酬(%)": avg_ret,
        "累計淨損益": net_pnl,
    }


def compute_journal_review(db_path: str = JOURNAL_DB_PATH) -> Dict[str, Any]:
    """產出實戰績效統計、燈號/紀律/模式分組復盤表與自動化洞察建議。"""
    trades = list_trades(db_path)
    if not trades:
        return {
            "total_trades": 0,
            "total_pnl": 0.0,
            "win_rate_pct": 0.0,
            "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0,
            "profit_factor": 0.0,
            "by_risk_light": [],
            "by_discipline": [],
            "by_mode": [],
            "insights": ["尚未登錄任何已結案交易，累積交易後將自動統計您的燈號勝率與操作紀律。"],
        }

    wins = [t for t in trades if t["淨損益"] > 0]
    losses = [t for t in trades if t["淨損益"] <= 0]
    total_pnl = round(sum(t["淨損益"] for t in trades), 2)
    win_rate_pct = round(len(wins) / len(trades) * 100.0, 1)
    avg_win_pct = round(sum(t["報酬率(%)"] for t in wins) / len(wins), 2) if wins else 0.0
    avg_loss_pct = round(sum(t["報酬率(%)"] for t in losses) / len(losses), 2) if losses else 0.0

    gross_profit = sum(t["淨損益"] for t in wins)
    gross_loss = abs(sum(t["淨損益"] for t in losses))
    profit_factor = round(gross_profit / gross_loss, 2) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)

    by_risk_light = [
        _summarize_group([t for t in trades if t["進場燈號"] == light], "進場燈號", light)
        for light in ("綠燈", "黃燈", "紅燈")
        if any(t["進場燈號"] == light for t in trades)
    ]

    by_discipline = []
    followed_rows = [t for t in trades if t["遵守閘門"]]
    violated_rows = [t for t in trades if not t["遵守閘門"]]
    if followed_rows:
        by_discipline.append(_summarize_group(followed_rows, "紀律執行", "✅ 遵守閘門進場"))
    if violated_rows:
        by_discipline.append(_summarize_group(violated_rows, "紀律執行", "⚠️ 違規強行進場"))

    by_mode = [
        _summarize_group([t for t in trades if t["模式"] == m], "操作模式", m)
        for m in ("存股模式", "短線模式")
        if any(t["模式"] == m for t in trades)
    ]

    insights: List[str] = []
    if followed_rows and violated_rows:
        f_wr = len([r for r in followed_rows if r["淨損益"] > 0]) / len(followed_rows) * 100.0
        v_wr = len([r for r in violated_rows if r["淨損益"] > 0]) / len(violated_rows) * 100.0
        if f_wr > v_wr:
            insights.append(
                f"紀律驗證：遵守進場閘門之勝率為 {f_wr:.1f}%，明顯高於違規強行進場的 {v_wr:.1f}%，務必堅持閘門濾網。"
            )
    if any(g["進場燈號"] == "紅燈" and g["累計淨損益"] < 0 for g in by_risk_light):
        insights.append("風險檢討：您在紅燈期間進場的交易累計為虧損，建議嚴格落實紅燈停止開倉鐵律。")
    if profit_factor >= 1.5:
        insights.append(f"整體賺賠結構良好，實戰獲利因子達 {profit_factor:.2f}（≥ 1.5），可維持既有風控節奏。")
    elif profit_factor < 1.0:
        insights.append(f"目前實戰獲利因子為 {profit_factor:.2f}（< 1.0），建議檢查是否停損執行過慢或盈虧比不足 2:1。")

    if not insights:
        insights.append(f"目前累計 {len(trades)} 筆實戰交易，整體勝率 {win_rate_pct:.1f}%，持續紀錄將可看出更明顯的統計趨勢。")

    return {
        "total_trades": len(trades),
        "total_pnl": total_pnl,
        "win_rate_pct": win_rate_pct,
        "avg_win_pct": avg_win_pct,
        "avg_loss_pct": avg_loss_pct,
        "profit_factor": profit_factor,
        "by_risk_light": by_risk_light,
        "by_discipline": by_discipline,
        "by_mode": by_mode,
        "insights": insights,
    }
