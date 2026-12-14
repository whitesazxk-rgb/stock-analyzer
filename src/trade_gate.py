"""持股帳本與統一進退場裁判引擎（Master Trade Gate）。"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from typing import Any, Dict, List, Optional

from src.config import DATA_DIR
from src.market_data import normalize_symbol


PORTFOLIO_PATH = os.path.join(DATA_DIR, "portfolio.json")
LIGHT_EXPOSURE_LIMITS = {
    "紅燈": 30.0,
    "黃燈": 55.0,
    "綠燈": 85.0,
}


@dataclass
class PositionRecord:
    """單一持股帳本紀錄。"""

    symbol: str
    shares: int
    avg_cost: float
    highest_price: float
    entry_date: str
    mode: str = "存股模式"
    note: str = ""


@dataclass
class GateCheckItem:
    """單項進場檢核結果。"""

    rule: str
    passed: bool
    detail: str


@dataclass
class EntryGateVerdict:
    """統一進場裁判閘門結論。"""

    allowed: bool
    verdict_label: str
    checks: List[GateCheckItem]
    max_allowed_shares: int
    reason_summary: str


@dataclass
class ExitVerdict:
    """既有持股自動退場 / 減碼裁判結論。"""

    symbol: str
    shares: int
    avg_cost: float
    latest_price: float
    pnl_amount: float
    pnl_pct: float
    action: str
    suggested_sell_shares: int
    trailing_stop_price: float
    stage: str
    reason: str


def _canonical_symbol(raw_symbol: str) -> str:
    """將輸入代碼轉為帳本標準代碼。"""
    candidates = normalize_symbol(raw_symbol)
    return candidates[0] if candidates else raw_symbol.strip().upper()


def load_portfolio(path: str = PORTFOLIO_PATH) -> Dict[str, Any]:
    """讀取本地持股帳本 JSON；若檔案不存在或損毀則回傳空帳本。"""
    default_data: Dict[str, Any] = {"total_capital": 1_000_000.0, "positions": []}
    if not os.path.exists(path):
        return default_data
    try:
        with open(path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        if not isinstance(data, dict):
            return default_data
        return {
            "total_capital": float(data.get("total_capital", 1_000_000.0)),
            "positions": list(data.get("positions", [])),
        }
    except Exception:
        return default_data


def save_portfolio(data: Dict[str, Any], path: str = PORTFOLIO_PATH) -> None:
    """寫入持股帳本至本地 JSON。"""
    os.makedirs(os.path.dirname(path) or DATA_DIR, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fp:
        json.dump(data, fp, ensure_ascii=False, indent=2)


def upsert_position(
    symbol: str,
    shares: int,
    avg_cost: float,
    mode: str = "存股模式",
    entry_date: str = "",
    note: str = "",
    path: str = PORTFOLIO_PATH,
) -> Dict[str, Any]:
    """新增或更新持股明細，並持久化存檔。"""
    canon = _canonical_symbol(symbol)
    data = load_portfolio(path)
    positions: List[Dict[str, Any]] = data["positions"]

    effective_date = entry_date.strip() or datetime.now().strftime("%Y-%m-%d")
    new_rec = PositionRecord(
        symbol=canon,
        shares=int(shares),
        avg_cost=round(float(avg_cost), 2),
        highest_price=round(float(avg_cost), 2),
        entry_date=effective_date,
        mode=mode,
        note=note.strip(),
    )

    updated = False
    for idx, pos in enumerate(positions):
        if str(pos.get("symbol", "")).upper() == canon:
            old_high = float(pos.get("highest_price") or avg_cost)
            new_rec.highest_price = round(max(old_high, float(avg_cost)), 2)
            positions[idx] = asdict(new_rec)
            updated = True
            break

    if not updated:
        positions.append(asdict(new_rec))

    save_portfolio(data, path)
    return data


def remove_position(symbol: str, path: str = PORTFOLIO_PATH) -> Dict[str, Any]:
    """從帳本移除指定股票。"""
    canon = _canonical_symbol(symbol)
    raw_upper = symbol.strip().upper()
    data = load_portfolio(path)
    data["positions"] = [
        pos
        for pos in data["positions"]
        if str(pos.get("symbol", "")).upper() not in {canon, raw_upper}
    ]
    save_portfolio(data, path)
    return data


def evaluate_portfolio_exposure(
    positions: List[Dict[str, Any]],
    latest_prices: Dict[str, float],
    total_capital: float,
    risk_light: str = "綠燈",
) -> Dict[str, Any]:
    """計算總持股水位、未實現損益與大盤風險燈號下的超標/可用資金。"""
    total_market_value = 0.0
    total_cost = 0.0

    for pos in positions:
        sym = str(pos.get("symbol", "")).upper()
        sh = int(pos.get("shares", 0))
        cost = float(pos.get("avg_cost", 0.0))
        price = float(latest_prices.get(sym, cost))
        total_market_value += sh * price
        total_cost += sh * cost

    capital = max(1.0, float(total_capital))
    exposure_pct = round(total_market_value / capital * 100.0, 2)
    max_exposure_pct = LIGHT_EXPOSURE_LIMITS.get(risk_light, 85.0)
    is_over_exposed = exposure_pct > max_exposure_pct

    max_allowed_value = capital * (max_exposure_pct / 100.0)
    excess_amount = round(max(0.0, total_market_value - max_allowed_value), 0)
    available_cash_for_entry = round(max(0.0, max_allowed_value - total_market_value), 0)
    total_pnl = round(total_market_value - total_cost, 0)
    total_pnl_pct = round((total_pnl / total_cost * 100.0), 2) if total_cost > 0 else 0.0

    return {
        "total_market_value": round(total_market_value, 0),
        "total_cost": round(total_cost, 0),
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "exposure_pct": exposure_pct,
        "max_exposure_pct": max_exposure_pct,
        "is_over_exposed": is_over_exposed,
        "excess_amount": excess_amount,
        "available_cash_for_entry": available_cash_for_entry,
    }


def evaluate_entry_gate(
    risk_light: str,
    current_exposure_pct: float,
    total_capital: float,
    entry_price: float,
    suggested_shares: int,
    weinstein_stage: str,
    meets_rr_rule: bool,
    risk_reward_ratio: float,
    etf_status: str = "",
    upcoming_stock_events: Optional[List[Dict[str, Any]]] = None,
) -> EntryGateVerdict:
    """6 道硬性進場檢核閘門，整合大盤燈號、總倉位上限、個股體質與財報除權息避雷。"""
    max_exposure_pct = LIGHT_EXPOSURE_LIMITS.get(risk_light, 85.0)
    ev_list = upcoming_stock_events or []
    ev_detail = (
        "未來 3 天內無已知財報／法說或除權息事件"
        if not ev_list
        else "近期避雷事件：" + "、".join(f"{e.get('event', '事件')}({e.get('date', '')})" for e in ev_list)
    )
    checks: List[GateCheckItem] = [
        GateCheckItem(
            rule="1. 大盤風險燈號",
            passed=(risk_light == "綠燈"),
            detail=(
                "目前為綠燈，允許依紀律開倉"
                if risk_light == "綠燈"
                else f"目前為「{risk_light}」，禁止新開倉（紅燈上限 30% / 黃燈停止開倉）"
            ),
        ),
        GateCheckItem(
            rule="2. 總持股水位上限",
            passed=(current_exposure_pct < max_exposure_pct),
            detail=f"目前水位 {current_exposure_pct:.1f}% / 燈號上限 {max_exposure_pct:.0f}%",
        ),
        GateCheckItem(
            rule="3. 溫斯坦技術循環",
            passed=("第四階段" not in weinstein_stage),
            detail=(
                f"當前為 {weinstein_stage}"
                if "第四階段" not in weinstein_stage
                else "處於第四階段下跌期，嚴禁接刀買進"
            ),
        ),
        GateCheckItem(
            rule="4. 盈虧比門檻 (≥ 2:1)",
            passed=bool(meets_rr_rule),
            detail=f"預估盈虧比 {risk_reward_ratio:.2f} : 1",
        ),
        GateCheckItem(
            rule="5. ETF 季調避雷檢查",
            passed=("倒貨風險" not in etf_status and "剔除踩踏" not in etf_status),
            detail=etf_status or "非 ETF 被動倒貨或踩踏警戒期",
        ),
        GateCheckItem(
            rule="6. 個股財報／除權息避雷",
            passed=(len(ev_list) == 0),
            detail=ev_detail,
        ),
    ]

    remaining_pct = max(0.0, max_exposure_pct - current_exposure_pct)
    available_budget = float(total_capital) * (remaining_pct / 100.0)
    budget_cap_shares = int(available_budget / entry_price) if entry_price > 0 else 0
    max_allowed_shares = max(0, min(int(suggested_shares), budget_cap_shares))

    all_passed = all(c.passed for c in checks) and max_allowed_shares > 0
    if all_passed:
        return EntryGateVerdict(
            allowed=True,
            verdict_label="✅ 放行進場",
            checks=checks,
            max_allowed_shares=max_allowed_shares,
            reason_summary=f"6 道檢核全數通過，受總倉位上限約束，最多可進場 {max_allowed_shares:,} 股。",
        )

    failed_rules = [c.rule for c in checks if not c.passed]
    if not failed_rules and max_allowed_shares == 0:
        failed_rules.append("剩餘可用資金不足以買進")

    return EntryGateVerdict(
        allowed=False,
        verdict_label="🚫 禁止進場",
        checks=checks,
        max_allowed_shares=0,
        reason_summary="未通過項目：" + "、".join(failed_rules),
    )


def evaluate_exit_verdict(
    pos: Dict[str, Any],
    latest_price: float,
    sma10: float,
    sma50: float,
    swing_low: float,
    weinstein_stage: str,
    risk_light: str,
    is_over_exposed: bool,
    etf_status: str = "",
    vol_ratio: float = 1.0,
    breakdown_count: int = 1,
    ma60_resistance_hit: bool = False,
    sma60: float = 0.0,
) -> ExitVerdict:
    """依據個股型態破位、成本停損、高檔回吐與紅燈減碼邏輯，判定持股處置方式。"""
    sym = str(pos.get("symbol", ""))
    shares = int(pos.get("shares", 0))
    avg_cost = float(pos.get("avg_cost", 0.0))
    mode = str(pos.get("mode", "存股模式"))

    pnl_amount = round((latest_price - avg_cost) * shares, 2)
    pnl_pct = round((latest_price / avg_cost - 1.0) * 100.0, 2) if avg_cost > 0 else 0.0

    highest = max(float(pos.get("highest_price") or avg_cost), latest_price)
    max_gain_pct = ((highest / avg_cost - 1.0) * 100.0) if avg_cost > 0 else 0.0
    max_profit_per_share = highest - avg_cost
    drawback_from_high = highest - latest_price

    trailing_stop = round(max(swing_low, sma10 if mode == "短線模式" else sma50), 2)
    hard_stop_pct = -8.0 if mode == "短線模式" else -15.0

    # 1. 立即停損條件
    if "第四階段" in weinstein_stage:
        return ExitVerdict(
            symbol=sym,
            shares=shares,
            avg_cost=avg_cost,
            latest_price=round(latest_price, 2),
            pnl_amount=pnl_amount,
            pnl_pct=pnl_pct,
            action="🚨 立即停損出場",
            suggested_sell_shares=shares,
            trailing_stop_price=trailing_stop,
            stage=weinstein_stage,
            reason="已轉入溫斯坦第四階段（下跌期），建議全數出清嚴控本金虧損。",
        )

    if swing_low > 0 and latest_price < swing_low:
        if vol_ratio < 0.85 and breakdown_count <= 1 and pnl_pct > hard_stop_pct:
            return ExitVerdict(
                symbol=sym,
                shares=shares,
                avg_cost=avg_cost,
                latest_price=round(latest_price, 2),
                pnl_amount=pnl_amount,
                pnl_pct=pnl_pct,
                action="🟡 疑似低量假跌破（觀察隔日站回）",
                suggested_sell_shares=0,
                trailing_stop_price=trailing_stop,
                stage=weinstein_stage,
                reason=(
                    f"收盤價 ({latest_price:.2f}) 第 1 次跌破關鍵支撐 ({swing_low:.2f})，"
                    f"但量比僅 {vol_ratio:.2f}x (< 0.85x)，暫視為低量假跌破洗盤觀察隔日站回；"
                    f"「假跌破只能有一次」，若未站回或第 2 次破底無條件停損。"
                ),
            )
        extra_rule = (
            f"（第 {breakdown_count} 次跌破關鍵支撐，違反假跌破限一次鐵律）"
            if breakdown_count >= 2
            else f"（量比 {vol_ratio:.2f}x）"
        )
        return ExitVerdict(
            symbol=sym,
            shares=shares,
            avg_cost=avg_cost,
            latest_price=round(latest_price, 2),
            pnl_amount=pnl_amount,
            pnl_pct=pnl_pct,
            action="🚨 立即停損出場",
            suggested_sell_shares=shares,
            trailing_stop_price=trailing_stop,
            stage=weinstein_stage,
            reason=f"收盤價 ({latest_price:.2f}) 跌破關鍵前低防守位 ({swing_low:.2f}){extra_rule}，結構破壞破線出場。",
        )

    if pnl_pct <= hard_stop_pct:
        return ExitVerdict(
            symbol=sym,
            shares=shares,
            avg_cost=avg_cost,
            latest_price=round(latest_price, 2),
            pnl_amount=pnl_amount,
            pnl_pct=pnl_pct,
            action="🚨 立即停損出場",
            suggested_sell_shares=shares,
            trailing_stop_price=trailing_stop,
            stage=weinstein_stage,
            reason=f"未實現虧損達 {pnl_pct:.2f}%（觸及 {mode} {hard_stop_pct:.0f}% 停損上限）。",
        )

    # 2. 移動停利條件
    if max_gain_pct >= 10.0 and pnl_pct > 0 and max_profit_per_share > 0 and drawback_from_high >= max_profit_per_share * 0.5:
        return ExitVerdict(
            symbol=sym,
            shares=shares,
            avg_cost=avg_cost,
            latest_price=round(latest_price, 2),
            pnl_amount=pnl_amount,
            pnl_pct=pnl_pct,
            action="⚠️ 移動停利出場",
            suggested_sell_shares=shares,
            trailing_stop_price=trailing_stop,
            stage=weinstein_stage,
            reason=f"曾達最高浮盈 +{max_gain_pct:.1f}%，目前自高點回吐超過 50% 利潤，執行移動停利鎖住獲利。",
        )

    if mode == "短線模式" and pnl_pct > 0 and sma10 > 0 and latest_price < sma10:
        sell_half = max(1, shares // 2)
        return ExitVerdict(
            symbol=sym,
            shares=shares,
            avg_cost=avg_cost,
            latest_price=round(latest_price, 2),
            pnl_amount=pnl_amount,
            pnl_pct=pnl_pct,
            action="⚠️ 移動停利出場",
            suggested_sell_shares=sell_half,
            trailing_stop_price=trailing_stop,
            stage=weinstein_stage,
            reason=f"短線模式獲利中但收盤跌破 10MA ({sma10:.2f})，建議減碼停利 50%。",
        )

    if "倒貨風險" in etf_status and pnl_pct > 0:
        sell_half = max(1, shares // 2)
        return ExitVerdict(
            symbol=sym,
            shares=shares,
            avg_cost=avg_cost,
            latest_price=round(latest_price, 2),
            pnl_amount=pnl_amount,
            pnl_pct=pnl_pct,
            action="⚠️ 移動停利出場",
            suggested_sell_shares=sell_half,
            trailing_stop_price=trailing_stop,
            stage=weinstein_stage,
            reason="處於高股息 ETF 季調生效前夕倒貨風險期，建議逢高分批停利 50%。",
        )

    # 3. 紅燈倉位超標減碼
    if risk_light == "紅燈" and is_over_exposed:
        sell_half = max(1, shares // 2)
        return ExitVerdict(
            symbol=sym,
            shares=shares,
            avg_cost=avg_cost,
            latest_price=round(latest_price, 2),
            pnl_amount=pnl_amount,
            pnl_pct=pnl_pct,
            action="📉 紅燈建議減碼",
            suggested_sell_shares=sell_half,
            trailing_stop_price=trailing_stop,
            stage=weinstein_stage,
            reason="大盤觸發紅燈且目前總持股水位超過 30% 上限，建議減碼 50% 部位降低曝險。",
        )

    # 4. 下彎季線 60MA 反壓自動減倉 4 成
    if ma60_resistance_hit:
        sell_40 = max(1, round(shares * 0.4))
        ma60_txt = f" ({sma60:.2f})" if sma60 > 0 else ""
        return ExitVerdict(
            symbol=sym,
            shares=shares,
            avg_cost=avg_cost,
            latest_price=round(latest_price, 2),
            pnl_amount=pnl_amount,
            pnl_pct=pnl_pct,
            action="📉 季線反壓建議減倉4成",
            suggested_sell_shares=sell_40,
            trailing_stop_price=trailing_stop,
            stage=weinstein_stage,
            reason=f"反彈接近下彎季線 60MA{ma60_txt} 大頭部反壓，建議先減倉 40% 鎖定資金，待回測右肩支撐再補回。",
        )

    return ExitVerdict(
        symbol=sym,
        shares=shares,
        avg_cost=avg_cost,
        latest_price=round(latest_price, 2),
        pnl_amount=pnl_amount,
        pnl_pct=pnl_pct,
        action="🟢 續抱觀察",
        suggested_sell_shares=0,
        trailing_stop_price=trailing_stop,
        stage=weinstein_stage,
        reason="技術結構尚未破位且未觸發移動停利或紅燈超標減碼。",
    )
