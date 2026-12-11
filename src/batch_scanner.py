"""自選股與持股批次自動掃描器 ＋ 手機推播通知模組。"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from typing import Any, Dict, List, Optional

import requests

from src.config import DATA_DIR
from src.event_guard import check_stock_upcoming_events
from src.guru_tracker import fetch_tw_institutional_flows
from src.market_data import fetch_stock_bundle, normalize_symbol
from src.news_sentiment_monitor import run_daily_premarket_monitor
from src.technical import analyze_technicals
from src.trade_gate import (
    LIGHT_EXPOSURE_LIMITS,
    PORTFOLIO_PATH,
    evaluate_entry_gate,
    evaluate_exit_verdict,
    evaluate_portfolio_exposure,
    load_portfolio,
    save_portfolio,
)
from src.tw_strategy import calculate_position_sizing, evaluate_etf_rebalance


WATCHLIST_PATH = os.path.join(DATA_DIR, "watchlist.json")
DEFAULT_WATCHLIST_SYMBOLS = ["2330.TW", "2317.TW", "2454.TW", "0050.TW", "NVDA", "AAPL"]


@dataclass
class BatchScanReport:
    """每日全盤批次掃描（大盤燈號＋持股退場＋自選股進場）彙整報告。"""

    generated_at: str
    risk_light: str
    risk_score: float
    circuit_breaker_triggered: bool
    risk_action: str
    exposure: Dict[str, Any]
    exit_alerts: List[Dict[str, Any]]
    entry_candidates: List[Dict[str, Any]]
    entry_blocked: List[Dict[str, Any]]
    markdown_summary: str

    def to_dict(self) -> Dict[str, Any]:
        """轉為可序列化字典。"""
        return asdict(self)


def load_watchlist(path: str = WATCHLIST_PATH) -> List[str]:
    """讀取自選股追蹤清單 JSON；若不存在則回傳預設清單。"""
    if not os.path.exists(path):
        return list(DEFAULT_WATCHLIST_SYMBOLS)
    try:
        with open(path, "r", encoding="utf-8") as fp:
            payload = json.load(fp)
        raw = payload.get("symbols", []) if isinstance(payload, dict) else []
        cleaned = [str(s).strip() for s in raw if str(s).strip()]
        return cleaned or list(DEFAULT_WATCHLIST_SYMBOLS)
    except Exception:
        return list(DEFAULT_WATCHLIST_SYMBOLS)


def save_watchlist(symbols: List[str], path: str = WATCHLIST_PATH) -> List[str]:
    """將自選股清單正規化並去重保序後寫入 JSON。"""
    os.makedirs(os.path.dirname(path) or DATA_DIR, exist_ok=True)
    normalized: List[str] = []
    seen = set()
    for raw in symbols:
        text = str(raw).strip()
        if not text:
            continue
        candidates = normalize_symbol(text)
        canon = candidates[0] if candidates else text.upper()
        if canon not in seen:
            seen.add(canon)
            normalized.append(canon)

    with open(path, "w", encoding="utf-8") as fp:
        json.dump({"symbols": normalized}, fp, ensure_ascii=False, indent=2)
    return normalized


def format_batch_scan_summary(report: BatchScanReport) -> str:
    """產出適合手機推播閱讀的繁體中文精簡報告。"""
    icon = {"紅燈": "🔴", "黃燈": "🟡", "綠燈": "🟢"}.get(report.risk_light, "⚪")
    cb_note = " ⚡已熔斷" if report.circuit_breaker_triggered else ""
    exp = report.exposure
    action_exits = [e for e in report.exit_alerts if e.get("建議賣出股數", 0) > 0]

    lines = [
        f"【智慧股票每日戰報】{report.generated_at}",
        f"{icon} 大盤燈號：{report.risk_light}（風險分 {report.risk_score:.1f}/100{cb_note}）",
        f"📌 行動原則：{report.risk_action}",
        f"💼 目前總水位：{exp.get('exposure_pct', 0):.1f}% / 上限 {exp.get('max_exposure_pct', 85):.0f}%"
        + (" ⚠️超標" if exp.get("is_over_exposed") else " ✅安全"),
        "",
        f"🚨 持股退場/減碼警示（共 {len(action_exits)} 檔需處置）：",
    ]
    if action_exits:
        for e in action_exits:
            lines.append(
                f"  • {e['代碼']}：{e['裁判行動']}（建議賣 {e['建議賣出股數']:,} 股，損益 {e['損益(%)']:+.2f}%）— {e['原因']}"
            )
    else:
        lines.append("  • 無需緊急處置之持股（或帳本尚無持股）")

    lines.append("")
    lines.append(f"✅ 自選股放行進場名單（共 {len(report.entry_candidates)} 檔）：")
    if report.entry_candidates:
        for c in report.entry_candidates:
            lines.append(
                f"  • {c['代碼']}（現價 {c['現價']:,.2f}）：最多可買 {c['最多可買股數']:,} 股，盈虧比 {c['盈虧比']}:1"
            )
    else:
        lines.append("  • 今日無放行進場標的（皆未通過進場閘門）")

    lines.append("")
    lines.append(f"🚫 自選股遭閘門攔截：共 {len(report.entry_blocked)} 檔")
    for b in report.entry_blocked[:8]:
        lines.append(f"  • {b['代碼']}：{b['攔截原因']}")

    return "\n".join(lines)


def dispatch_notifications(
    summary_text: str,
    report_dict: Optional[Dict[str, Any]] = None,
    webhook_url: str = "",
    webhook_channel: str = "",
    telegram_token: str = "",
    telegram_chat_id: str = "",
) -> Dict[str, Any]:
    """將每日掃描摘要發送至 Telegram 與/或 Webhook（Discord / Slack / Generic）。"""
    tg_token = (telegram_token or os.getenv("TELEGRAM_BOT_TOKEN", "")).strip()
    tg_chat = (telegram_chat_id or os.getenv("TELEGRAM_CHAT_ID", "")).strip()
    wb_url = (webhook_url or os.getenv("WEBHOOK_URL", "")).strip()
    wb_channel = (webhook_channel or os.getenv("WEBHOOK_CHANNEL", "discord")).strip().lower()

    sent_channels: List[str] = []
    errors: List[str] = []

    if tg_token and tg_chat:
        try:
            tg_api = f"https://api.telegram.org/bot{tg_token}/sendMessage"
            resp = requests.post(
                tg_api,
                json={"chat_id": tg_chat, "text": summary_text[:4000]},
                timeout=12,
            )
            if 200 <= resp.status_code < 300:
                sent_channels.append("Telegram")
            else:
                errors.append(f"Telegram 回應異常 ({resp.status_code})")
        except Exception as exc:
            errors.append(f"Telegram 傳送失敗：{exc}")

    if wb_url:
        try:
            if wb_channel == "discord":
                payload: Dict[str, Any] = {"content": summary_text[:1900]}
            elif wb_channel == "slack":
                payload = {"text": summary_text}
            else:
                payload = {"summary": summary_text, "data": report_dict or {}}

            resp = requests.post(wb_url, json=payload, timeout=12)
            if 200 <= resp.status_code < 300:
                sent_channels.append(f"Webhook ({wb_channel})")
            else:
                errors.append(f"Webhook 回應異常 ({resp.status_code})")
        except Exception as exc:
            errors.append(f"Webhook 傳送失敗：{exc}")

    return {
        "sent": len(sent_channels) > 0,
        "channels": sent_channels,
        "errors": errors,
    }


def run_daily_batch_scan(
    api_key: str = "",
    send_notify: bool = False,
    watchlist_path: str = WATCHLIST_PATH,
    portfolio_path: str = PORTFOLIO_PATH,
) -> tuple[BatchScanReport, Dict[str, Any]]:
    """執行每日盤前＋持股退場＋自選股進場全盤掃描，並可選擇發送推播。"""
    premarket = run_daily_premarket_monitor(api_key=api_key)
    risk_light = premarket.risk_light

    portfolio = load_portfolio(portfolio_path)
    positions = portfolio.get("positions", [])
    total_capital = float(portfolio.get("total_capital", 1_000_000.0))

    # 1. 掃描既有持股並評估水位
    latest_prices: Dict[str, float] = {}
    pos_tech_map: Dict[str, Any] = {}
    pos_etf_map: Dict[str, str] = {}

    for pos in positions:
        sym = str(pos.get("symbol", "")).upper()
        if not sym:
            continue
        bundle = fetch_stock_bundle(sym, period="1y")
        if bundle is None:
            latest_prices[sym] = float(pos.get("avg_cost", 0.0))
            continue
        tech = analyze_technicals(bundle.history)
        latest_prices[sym] = tech.latest_close
        pos_tech_map[sym] = (bundle, tech)

        old_h = float(pos.get("highest_price") or pos.get("avg_cost", 0.0))
        if tech.latest_close > old_h:
            pos["highest_price"] = round(tech.latest_close, 2)

        if bundle.market == "TW":
            flows = fetch_tw_institutional_flows(bundle.symbol, days=20)
            etf_st, _, _ = evaluate_etf_rebalance(tech, flows)
            pos_etf_map[sym] = etf_st
        else:
            pos_etf_map[sym] = ""

    if positions:
        save_portfolio(portfolio, portfolio_path)

    exposure = evaluate_portfolio_exposure(positions, latest_prices, total_capital, risk_light)

    exit_alerts: List[Dict[str, Any]] = []
    for pos in positions:
        sym = str(pos.get("symbol", "")).upper()
        if sym not in pos_tech_map:
            exit_alerts.append(
                {
                    "代碼": sym,
                    "裁判行動": "⚠️ 無法取得行情",
                    "建議賣出股數": 0,
                    "現價": pos.get("avg_cost", 0.0),
                    "損益(%)": 0.0,
                    "防守價": 0.0,
                    "原因": "無法取得最新報價，請手動確認。",
                }
            )
            continue
        _, tech = pos_tech_map[sym]
        last_row = tech.df.iloc[-1]
        v = evaluate_exit_verdict(
            pos=pos,
            latest_price=tech.latest_close,
            sma10=float(last_row["SMA_10"]),
            sma50=float(last_row["SMA_50"]),
            swing_low=tech.key_swing_low,
            weinstein_stage=tech.weinstein_stage,
            risk_light=risk_light,
            is_over_exposed=exposure["is_over_exposed"],
            etf_status=pos_etf_map.get(sym, ""),
        )
        exit_alerts.append(
            {
                "代碼": v.symbol,
                "裁判行動": v.action,
                "建議賣出股數": v.suggested_sell_shares,
                "現價": v.latest_price,
                "損益(%)": v.pnl_pct,
                "防守價": v.trailing_stop_price,
                "原因": v.reason,
            }
        )

    # 2. 掃描自選股清單進場閘門
    watchlist = load_watchlist(watchlist_path)
    entry_candidates: List[Dict[str, Any]] = []
    entry_blocked: List[Dict[str, Any]] = []

    for sym in watchlist:
        bundle = fetch_stock_bundle(sym, period="1y")
        if bundle is None:
            entry_blocked.append(
                {
                    "代碼": sym,
                    "現價": 0.0,
                    "溫斯坦階段": "未知",
                    "攔截原因": "無法取得行情資料",
                }
            )
            continue

        tech = analyze_technicals(bundle.history)
        pos_plan = calculate_position_sizing(tech, total_capital=total_capital, risk_pct=1.5)
        etf_st = ""
        if bundle.market == "TW":
            flows = fetch_tw_institutional_flows(bundle.symbol, days=20)
            etf_st, _, _ = evaluate_etf_rebalance(tech, flows)

        event_info = check_stock_upcoming_events(bundle.symbol, days_ahead=3)
        gate = evaluate_entry_gate(
            risk_light=risk_light,
            current_exposure_pct=exposure["exposure_pct"],
            total_capital=total_capital,
            entry_price=tech.latest_close,
            suggested_shares=pos_plan.suggested_shares,
            weinstein_stage=tech.weinstein_stage,
            meets_rr_rule=pos_plan.meets_rr_rule,
            risk_reward_ratio=pos_plan.risk_reward_ratio,
            etf_status=etf_st,
            upcoming_stock_events=event_info["events"],
        )
        if gate.allowed:
            entry_candidates.append(
                {
                    "代碼": bundle.symbol,
                    "現價": round(tech.latest_close, 2),
                    "最多可買股數": gate.max_allowed_shares,
                    "停損價": pos_plan.stop_loss_price,
                    "目標價": pos_plan.target_price_1,
                    "盈虧比": pos_plan.risk_reward_ratio,
                    "溫斯坦階段": tech.weinstein_stage,
                }
            )
        else:
            entry_blocked.append(
                {
                    "代碼": bundle.symbol,
                    "現價": round(tech.latest_close, 2),
                    "溫斯坦階段": tech.weinstein_stage,
                    "攔截原因": gate.reason_summary,
                }
            )

    report = BatchScanReport(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        risk_light=risk_light,
        risk_score=premarket.risk_score,
        circuit_breaker_triggered=premarket.circuit_breaker_triggered,
        risk_action=premarket.risk_action,
        exposure=exposure,
        exit_alerts=exit_alerts,
        entry_candidates=entry_candidates,
        entry_blocked=entry_blocked,
        markdown_summary="",
    )
    report.markdown_summary = format_batch_scan_summary(report)

    notify_result: Dict[str, Any] = {"sent": False, "channels": [], "errors": []}
    if send_notify:
        notify_result = dispatch_notifications(
            report.markdown_summary, report_dict=report.to_dict()
        )

    return report, notify_result


def main() -> None:
    """CLI 執行入口（可搭配 Windows 工作排程定時觸發）。"""
    parser = argparse.ArgumentParser(description="執行自選股與持股每日批次掃描")
    parser.add_argument("--notify", action="store_true", help="掃描完成後發送手機/Webhook推播")
    parser.add_argument("--json", action="store_true", help="以 JSON 格式輸出報告")
    args = parser.parse_args()

    report, notify_res = run_daily_batch_scan(send_notify=args.notify)
    if args.json:
        print(
            json.dumps(
                {"report": report.to_dict(), "notify": notify_res},
                ensure_ascii=False,
                indent=2,
            )
        )
    else:
        print(report.markdown_summary)
        if args.notify:
            print(f"\n[推播狀態] sent={notify_res['sent']} channels={notify_res['channels']} errors={notify_res['errors']}")


if __name__ == "__main__":
    main()
