"""核心分析邏輯與本地快取單元測試。"""

from datetime import datetime
import os
import tempfile

import numpy as np
import pandas as pd

from src.ai_advisor import generate_ai_report
from src.backtest_engine import STRATEGY_OPTIONS, run_backtest
from src.batch_scanner import (
    BatchScanReport,
    dispatch_notifications,
    format_batch_scan_summary,
    load_watchlist,
    save_watchlist,
)
from src.cache import LocalCache
from src.decision import evaluate_profit_potential
from src.event_guard import check_stock_upcoming_events
from src.market_data import detect_market, is_index_symbol, normalize_symbol
from src.news_analysis import NewsItem, NewsSummary
from src.news_sentiment_monitor import (
    FilteredNewsItem,
    MacroEvent,
    analyze_news_with_llm,
    calculate_tw_risk_light,
    check_upcoming_macro_events,
    determine_risk_light,
    evaluate_market_extreme_signal,
)
from src.opportunity_scanner import (
    StockOpportunity,
    generate_swap_recommendations,
    score_1_to_4w_opportunity,
    score_1_to_4w_short_opportunity,
)
from src.rebound_radar import (
    analyze_rebound_setup,
    detect_downside_gaps,
    detect_ma60_resistance,
    detect_support_and_false_breakdown,
)
from src.technical import analyze_technicals
from src.trade_gate import (
    evaluate_entry_gate,
    evaluate_exit_verdict,
    load_portfolio,
    remove_position,
    upsert_position,
)
from src.trade_journal import (
    compute_journal_review,
    delete_trade,
    list_trades,
    log_closed_trade,
)
from src.tw_realtime import (
    RealtimeQuote,
    get_tw_market_status,
    merge_realtime_into_history,
    parse_twse_mis_item,
    to_twse_mis_channel,
)
from src.tw_strategy import calculate_position_sizing, evaluate_etf_rebalance
from src.twse_data import classify_sector_status


def _make_sample_ohlcv(days: int = 80) -> pd.DataFrame:
    dates = pd.date_range("2026-01-01", periods=days, freq="B")
    trend = np.linspace(100, 130, days)
    return pd.DataFrame(
        {
            "Open": trend - 0.5,
            "High": trend + 1.5,
            "Low": trend - 1.5,
            "Close": trend,
            "Volume": np.full(days, 10000),
        },
        index=dates,
    )


def test_technical_analysis_outputs_valid_score():
    df = _make_sample_ohlcv()
    res = analyze_technicals(df)
    assert 0.0 <= res.score <= 100.0
    assert res.latest_close == 130.0
    assert res.atr_14 > 0
    assert len(res.signals) >= 4


def test_profit_assessment_risk_reward():
    df = _make_sample_ohlcv()
    tech = analyze_technicals(df)
    news = NewsSummary(
        items=[NewsItem("AI demand surge", "", "", "Test", "利多", 0.7)],
        overall_score=75.0,
        sentiment_label="消息面偏多",
        pos_count=1,
        neg_count=0,
        neutral_count=0,
    )
    info = {"roe": 0.25, "revenue_growth": 0.2, "forward_pe": 20.0}
    res = evaluate_profit_potential(tech, news, info, smart_money_bonus=10.0)
    assert 0.0 <= res.short_term_score <= 100.0
    assert 0.0 <= res.long_term_score <= 100.0
    assert res.suggested_stop_loss < tech.latest_close < res.suggested_target
    assert res.risk_reward_ratio >= 1.4


def test_local_cache_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_file = os.path.join(tmpdir, "test_cache.db")
        c = LocalCache(db_path=db_file)
        c.set("k1", {"val": 123}, ttl_seconds=60)
        assert c.get("k1") == {"val": 123}
        assert c.get("missing") is None


def test_weinstein_stage_and_tw_position_sizing():
    df = _make_sample_ohlcv(days=160)
    tech = analyze_technicals(df)
    assert "第二階段" in tech.weinstein_stage
    assert "SMA_50" in tech.df.columns
    assert "SMA_150" in tech.df.columns

    plan = calculate_position_sizing(tech, total_capital=1_000_000, risk_pct=1.5)
    assert plan.max_loss_amount == 15_000
    assert plan.stop_loss_price < plan.entry_price < plan.target_price_1
    assert plan.risk_reward_ratio >= 2.0
    assert plan.meets_rr_rule is True
    assert (
        plan.pyramid_probe_shares + plan.pyramid_add_shares + plan.pyramid_chase_shares
        == plan.suggested_shares
    )


def test_etf_rebalance_dtc_detection():
    from datetime import datetime

    df = _make_sample_ohlcv(days=60)
    tech = analyze_technicals(df)  # Vol_MA20 = 10,000 股 = 10 張
    tw_flows = {"summary": {"投信合計(張)": 50}, "error": None}
    status, dtc, _ = evaluate_etf_rebalance(tech, tw_flows, now=datetime(2026, 6, 18))
    assert dtc == 5.0
    assert "倒貨風險" in status


def test_us_rule_based_report_no_attribute_error():
    df = _make_sample_ohlcv(days=80)
    tech = analyze_technicals(df)
    news = NewsSummary([], 50.0, "消息面中性", 0, 0, 0)
    info = {"name": "NVIDIA Corp", "roe": 0.3}
    assessment = evaluate_profit_potential(tech, news, info)
    report, used_ai = generate_ai_report(
        symbol="NVDA",
        info=info,
        tech=tech,
        news=news,
        assessment=assessment,
        guru_notes="",
        api_key="",
    )
    assert used_ai is False
    assert "NVDA" in report
    assert "近 20 日支撐參考" in report


def test_index_symbol_aliases_and_market_detection():
    assert normalize_symbol("台指") == ["^TWII"]
    assert normalize_symbol("大盤") == ["^TWII"]
    assert normalize_symbol("TWII") == ["^TWII"]
    assert normalize_symbol("費半") == ["^SOX"]
    assert detect_market("^TWII") == "TW"
    assert detect_market("^TWOII") == "TW"
    assert detect_market("^GSPC") == "US"
    assert is_index_symbol("^TWII") is True
    assert is_index_symbol("2330.TW") is False


def test_risk_light_rules():
    ev = [MacroEvent("2026-12-13", "美國 CPI", "high", "影響利率", 2)]
    # 紅燈優先：sentiment <= -3 且 SOX 跌幅超過 2%
    light, action, _ = determine_risk_light(-3, -2.5, ev)
    assert light == "紅燈"
    assert "減碼防禦" in action

    # 黃燈：未來 3 天內有重大總經事件
    light, action, _ = determine_risk_light(0, 0.5, ev)
    assert light == "黃燈"
    assert "控管倉位" in action

    # 綠燈：無重大事件且未達紅燈門檻
    light, action, _ = determine_risk_light(1, -1.0, [])
    assert light == "綠燈"
    assert "正常觀察" in action


def test_macro_events_window():
    from datetime import date
    import json

    sample = {
        "events": [
            {"date": "2026-12-13", "event": "CPI", "importance": "high", "impact_note": "test"},
            {"date": "2026-12-20", "event": "遠期事件", "importance": "high", "impact_note": "skip"},
            {"date": "2026-12-12", "event": "低重要度", "importance": "low", "impact_note": "skip"},
        ]
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        path = os.path.join(tmpdir, "macro_events.json")
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(sample, fp, ensure_ascii=False)
        events = check_upcoming_macro_events(days_ahead=3, events_path=path, today=date(2026, 12, 11))
        assert len(events) == 1
        assert events[0].event == "CPI"
        assert events[0].days_until == 2


def test_premarket_rule_fallback_sentiment():
    items = [
        FilteredNewsItem(
            title="關稅與通膨風險升溫，外資賣超半導體權值股",
            summary="市場擔心聯準會延後降息，AI 族群面臨下修壓力",
            link="https://example.com",
            published="2026-12-11 08:00",
            source="鉅亨網台股",
            matched_keywords=["關稅", "通膨", "外資", "半導體", "聯準會", "AI"],
        )
    ]
    res = analyze_news_with_llm(items, api_key="")
    assert res.used_ai is False
    assert isinstance(res.sentiment_score, int)
    assert -5 <= res.sentiment_score <= 5
    assert 1 <= len(res.key_risks) <= 3
    assert len(res.affected_sectors) >= 1


def test_calculate_tw_risk_light_scoring_and_circuit_breaker():
    # 1. 費半單日重挫 <= -4.0 觸發熔斷紅燈
    r_sox = calculate_tw_risk_light(-4.69, 50.0, 0.0, 2.0, False)
    assert r_sox["light"] == "紅燈"
    assert r_sox["circuit_breaker_triggered"] is True
    assert r_sox["breakdown"] == {"sox": 100, "foreign": 35, "fx": 35, "news": 30.0}
    assert r_sox["total_risk_score"] == round(0.30 * 100 + 0.25 * 35 + 0.20 * 35 + 0.25 * 30.0, 1)

    # 2. 外資單日賣超 <= -450 億觸發熔斷紅燈
    r_foreign = calculate_tw_risk_light(0.5, -501.0, 0.0, 2.0, False)
    assert r_foreign["light"] == "紅燈"
    assert r_foreign["circuit_breaker_triggered"] is True

    # 3. 24 小時內重大事件 + 情緒 <= -3.0 觸發熔斷紅燈
    r_event = calculate_tw_risk_light(0.5, 50.0, 0.0, -3.0, True)
    assert r_event["light"] == "紅燈"
    assert r_event["circuit_breaker_triggered"] is True

    # 4. 黃燈區間（40 <= score < 65 且未熔斷）
    r_yellow = calculate_tw_risk_light(-1.0, -150.0, 0.20, 0.0, False)
    # 0.30*60 + 0.25*65 + 0.20*70 + 0.25*50 = 18 + 16.25 + 14 + 12.5 = 60.75 -> 60.8
    assert r_yellow["light"] == "黃燈"
    assert r_yellow["circuit_breaker_triggered"] is False
    assert 40 <= r_yellow["total_risk_score"] < 65

    # 5. 綠燈區間（score < 40 且未熔斷）
    r_green = calculate_tw_risk_light(2.0, 150.0, -0.30, 3.0, False)
    # 0.30*10 + 0.25*10 + 0.20*15 + 0.25*20 = 3 + 2.5 + 3 + 5 = 13.5
    assert r_green["light"] == "綠燈"
    assert r_green["circuit_breaker_triggered"] is False
    assert r_green["total_risk_score"] == 13.5


def test_backtest_engine_metrics_and_no_crash():
    df = _make_sample_ohlcv(days=180)
    for strat in STRATEGY_OPTIONS:
        res = run_backtest(df, strategy_name=strat, initial_capital=1_000_000.0, market="TW")
        assert 0.0 <= res.win_rate_pct <= 100.0
        assert res.max_drawdown_pct <= 0.0
        assert res.final_equity > 0.0
        assert not res.equity_curve.isna().any().any()


def test_market_extreme_signals():
    high_fear = evaluate_market_extreme_signal(32.5, 20.0, 18.0)
    assert any("VIX" in s and "32.50" in s for s in high_fear)
    assert any("極度恐懼" in s for s in high_fear)

    high_greed = evaluate_market_extreme_signal(12.0, 15.0, 85.0)
    assert any("過度自滿" in s for s in high_greed)
    assert any("極度貪婪" in s for s in high_greed)


def test_twse_sector_classification():
    s1, a1 = classify_sector_status("電子工業類指數", 82.5)
    assert "過熱" in s1 and a1 is not None

    s2, a2 = classify_sector_status("電子工業類指數", 50.0)
    assert "失血" in s2 and a2 is not None

    s3, a3 = classify_sector_status("生技醫療類指數", 9.5)
    assert "避險" in s3 and a3 is not None


def test_portfolio_crud_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        pf_path = os.path.join(tmpdir, "portfolio.json")
        upsert_position("2330", 1000, 1000.0, mode="存股模式", path=pf_path)
        pf = load_portfolio(pf_path)
        assert len(pf["positions"]) == 1
        assert pf["positions"][0]["symbol"] == "2330.TW"

        upsert_position("2330.TW", 2000, 1050.0, mode="短線模式", path=pf_path)
        pf = load_portfolio(pf_path)
        assert len(pf["positions"]) == 1
        assert pf["positions"][0]["shares"] == 2000

        remove_position("2330", path=pf_path)
        pf = load_portfolio(pf_path)
        assert len(pf["positions"]) == 0


def test_entry_gate_rules():
    # 1. 紅燈攔截
    g_red = evaluate_entry_gate("紅燈", 10.0, 1_000_000, 100.0, 2000, "第二階段（上升期）", True, 2.5)
    assert g_red.allowed is False
    assert "禁止進場" in g_red.verdict_label

    # 2. 第四階段攔截
    g_st4 = evaluate_entry_gate("綠燈", 10.0, 1_000_000, 100.0, 2000, "第四階段（下跌期）", True, 2.5)
    assert g_st4.allowed is False

    # 3. 盈虧比不足攔截
    g_rr = evaluate_entry_gate("綠燈", 10.0, 1_000_000, 100.0, 2000, "第二階段（上升期）", False, 1.4)
    assert g_rr.allowed is False

    # 4. 綠燈全過，且受剩餘可用水位上限約束 (85% - 80% = 5% -> 50,000 -> 最多 500 股)
    g_ok = evaluate_entry_gate("綠燈", 80.0, 1_000_000, 100.0, 2000, "第二階段（上升期）", True, 2.5)
    assert g_ok.allowed is True
    assert g_ok.max_allowed_shares == 500


def test_exit_verdict_rules():
    pos = {"symbol": "2330.TW", "shares": 2000, "avg_cost": 100.0, "highest_price": 120.0, "mode": "短線模式"}

    # 1. 跌破前低立即停損
    v_stop = evaluate_exit_verdict(pos, 95.0, 98.0, 96.0, 97.0, "第二階段（上升期）", "綠燈", False)
    assert "立即停損" in v_stop.action
    assert v_stop.suggested_sell_shares == 2000

    # 2. 高檔回吐超過一半獲利 -> 移動停利
    v_tp = evaluate_exit_verdict(pos, 108.0, 110.0, 102.0, 100.0, "第二階段（上升期）", "綠燈", False)
    assert "移動停利" in v_tp.action
    assert v_tp.suggested_sell_shares == 2000

    # 3. 紅燈且總倉位超標 -> 建議減碼 50%
    pos_small = {"symbol": "2330.TW", "shares": 2000, "avg_cost": 100.0, "highest_price": 105.0, "mode": "存股模式"}
    v_red = evaluate_exit_verdict(pos_small, 104.0, 103.0, 99.0, 98.0, "第二階段（上升期）", "紅燈", True)
    assert "紅燈建議減碼" in v_red.action
    assert v_red.suggested_sell_shares == 1000

    # 4. 正常續抱
    v_hold = evaluate_exit_verdict(pos_small, 104.0, 103.0, 99.0, 98.0, "第二階段（上升期）", "綠燈", False)
    assert "續抱觀察" in v_hold.action
    assert v_hold.suggested_sell_shares == 0


def test_watchlist_crud_roundtrip():
    with tempfile.TemporaryDirectory() as tmpdir:
        wl_path = os.path.join(tmpdir, "watchlist.json")
        saved = save_watchlist(["2330", "2330.TW", "nvda", " ", "台指"], path=wl_path)
        assert saved == ["2330.TW", "NVDA", "^TWII"]
        loaded = load_watchlist(wl_path)
        assert loaded == ["2330.TW", "NVDA", "^TWII"]


def test_batch_scan_summary_and_dry_notify(monkeypatch):
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    monkeypatch.delenv("WEBHOOK_URL", raising=False)

    rep = BatchScanReport(
        generated_at="2026-12-11 22:20:00",
        risk_light="黃燈",
        risk_score=52.0,
        circuit_breaker_triggered=False,
        risk_action="警戒防禦：停止新開倉",
        exposure={"exposure_pct": 40.0, "max_exposure_pct": 55.0, "is_over_exposed": False},
        exit_alerts=[
            {
                "代碼": "2317.TW",
                "裁判行動": "🚨 立即停損出場",
                "建議賣出股數": 1000,
                "損益(%)": -9.5,
                "原因": "跌破前低",
            }
        ],
        entry_candidates=[
            {
                "代碼": "2330.TW",
                "現價": 1050.0,
                "最多可買股數": 500,
                "盈虧比": 2.4,
            }
        ],
        entry_blocked=[{"代碼": "NVDA", "攔截原因": "未通過項目：1. 大盤風險燈號"}],
        markdown_summary="",
    )
    summary = format_batch_scan_summary(rep)
    assert "黃燈" in summary
    assert "2317.TW" in summary
    assert "2330.TW" in summary
    assert "NVDA" in summary

    notify_res = dispatch_notifications(summary)
    assert notify_res["sent"] is False
    assert notify_res["channels"] == []


def test_stock_event_guard_and_entry_gate_block():
    from datetime import date
    import json

    sample = {
        "events": [
            {"symbol": "2330.TW", "date": "2026-12-13", "event": "季報公布", "type": "財報"},
            {"symbol": "2330.TW", "date": "2026-12-25", "event": "遠期法說", "type": "法說會"},
        ]
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        ev_path = os.path.join(tmpdir, "stock_events.json")
        with open(ev_path, "w", encoding="utf-8") as fp:
            json.dump(sample, fp, ensure_ascii=False)

        info = check_stock_upcoming_events(
            "2330", days_ahead=3, events_path=ev_path, today=date(2026, 12, 11), use_remote=False
        )
        assert info["has_upcoming_event"] is True
        assert len(info["events"]) == 1

        gate = evaluate_entry_gate(
            "綠燈",
            10.0,
            1_000_000,
            100.0,
            2000,
            "第二階段（上升期）",
            True,
            2.5,
            upcoming_stock_events=info["events"],
        )
        assert gate.allowed is False
        assert "個股財報／除權息避雷" in gate.reason_summary


def test_trade_journal_crud_and_review():
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "journal.db")
        id1 = log_closed_trade(
            "2330", 1000, 1000.0, 1100.0, "2026-11-01", "2026-11-20",
            mode="存股模式", risk_light="綠燈", followed_gate=True, db_path=db_path
        )
        id2 = log_closed_trade(
            "NVDA", 10, 150.0, 130.0, "2026-12-01", "2026-12-10",
            mode="短線模式", risk_light="紅燈", followed_gate=False, db_path=db_path
        )
        assert id1 > 0 and id2 > 0
        rows = list_trades(db_path)
        assert len(rows) == 2

        rev = compute_journal_review(db_path)
        assert rev["total_trades"] == 2
        assert rev["win_rate_pct"] == 50.0
        assert rev["profit_factor"] > 1.0
        assert len(rev["by_risk_light"]) == 2
        assert len(rev["by_discipline"]) == 2
        assert any("紀律驗證" in msg for msg in rev["insights"])

        delete_trade(id2, db_path=db_path)
        assert len(list_trades(db_path)) == 1


def test_opportunity_1_to_4w_scoring():
    high_score, hi, _, tag_hi = score_1_to_4w_opportunity(
        tech_score=80.0,
        weinstein_stage="第二階段（主升/上升期）",
        rs_20d=6.5,
        smart_money_score=10.0,
        news_score=70.0,
        risk_reward_ratio=2.5,
        has_upcoming_event=False,
        etf_status="",
    )
    assert high_score >= 80.0
    assert tag_hi == "🔥 優先候選"
    assert len(hi) >= 3

    low_score, _, warn, tag_lo = score_1_to_4w_opportunity(
        tech_score=30.0,
        weinstein_stage="第四階段（下跌期）",
        rs_20d=-6.0,
        smart_money_score=-8.0,
        news_score=35.0,
        risk_reward_ratio=1.2,
        has_upcoming_event=True,
        etf_status="",
    )
    assert low_score < 20.0
    assert tag_lo == "⚠️ 轉弱避開"
    assert len(warn) >= 3


def test_swap_recommendations_logic():
    weak_hold = StockOpportunity(
        symbol="2603.TW", name="長榮", market="TW", latest_close=180.0,
        potential_score=38.0, rs_20d_vs_benchmark=-4.0,
        weinstein_stage="第四階段（下跌期）", tech_score=35.0, news_score=45.0,
        smart_money_note="", stop_loss=170.0, target_price=200.0,
        risk_reward_ratio=2.0, has_upcoming_event=False, event_summary="", etf_status="",
    )
    strong_hold = StockOpportunity(
        symbol="2330.TW", name="台積電", market="TW", latest_close=1050.0,
        potential_score=78.0, rs_20d_vs_benchmark=4.0,
        weinstein_stage="第二階段（上升期）", tech_score=80.0, news_score=65.0,
        smart_money_note="", stop_loss=1000.0, target_price=1150.0,
        risk_reward_ratio=2.5, has_upcoming_event=False, event_summary="", etf_status="",
    )
    best_cand = StockOpportunity(
        symbol="2308.TW", name="台達電", market="TW", latest_close=420.0,
        potential_score=82.0, rs_20d_vs_benchmark=8.0,
        weinstein_stage="第二階段（上升期）", tech_score=84.0, news_score=70.0,
        smart_money_note="", stop_loss=395.0, target_price=480.0,
        risk_reward_ratio=2.8, has_upcoming_event=False, event_summary="", etf_status="",
    )
    meta = {
        "2603.TW": {"avg_cost": 190.0},
        "2330.TW": {"avg_cost": 980.0},
    }

    # 1. 綠燈環境：弱股 (38) 對 強股 (82) 分差 +44 >= 18 -> 強烈建議換股；強股 (78) 分差 +4 -> 續抱
    recs_green = generate_swap_recommendations(
        [weak_hold, strong_hold], meta, [best_cand], risk_light="綠燈", is_over_exposed=False
    )
    assert recs_green[0].verdict == "🔄 強烈建議換股"
    assert recs_green[0].target_symbol == "2308.TW"
    assert recs_green[1].verdict == "🟢 建議續抱原股"

    # 2. 紅燈環境：第四階段弱股優先建議賣出轉現金
    recs_red = generate_swap_recommendations(
        [weak_hold], meta, [best_cand], risk_light="紅燈", is_over_exposed=False
    )
    assert recs_red[0].verdict == "🔴 建議賣出轉現金"


def test_short_opportunity_1_to_4w_scoring():
    # 1. 第四階段空頭＋弱於大盤 -8%＋法人賣超＋消息偏空＋正常 RSI -> 高分優先放空
    sc_high, reasons, warns, tag = score_1_to_4w_short_opportunity(
        tech_score=25.0,
        weinstein_stage="第四階段（下跌期）",
        rs_20d=-8.5,
        smart_money_score=-8.0,
        news_score=30.0,
        rsi_14=42.0,
        has_upcoming_event=False,
        etf_status="",
    )
    assert sc_high >= 80.0
    assert tag == "🐻 優先放空候選"
    assert len(reasons) >= 3
    assert warns == []

    # 2. 第二階段多頭強勢股 -> 低分不適合做空
    sc_low, _, warns_bull, tag_bull = score_1_to_4w_short_opportunity(
        tech_score=80.0,
        weinstein_stage="第二階段（上升期）",
        rs_20d=6.0,
        smart_money_score=8.0,
        news_score=70.0,
        rsi_14=62.0,
        has_upcoming_event=False,
        etf_status="",
    )
    assert sc_low < 20.0
    assert tag_bull == "🚫 不適合做空"
    assert len(warns_bull) >= 2

    # 3. RSI <= 25 超賣＋除權息/財報事件 -> 觸發防嘎空／強制回補警告
    sc_warn, _, warns_sq, tag_sq = score_1_to_4w_short_opportunity(
        tech_score=25.0,
        weinstein_stage="第四階段（下跌期）",
        rs_20d=-8.5,
        smart_money_score=-8.0,
        news_score=30.0,
        rsi_14=22.0,
        has_upcoming_event=True,
        etf_status="",
    )
    assert tag_sq == "⏳ 謹防嘎空／待反彈"
    assert sc_warn < sc_high
    assert len(warns_sq) >= 2


def test_detect_downside_gaps():
    dates = pd.date_range("2026-11-01", periods=10, freq="B")
    # Day 4 跳空下跌：Day 3 Low=100, Day 4 High=94 -> 未回補缺口 94~100
    df_unfilled = pd.DataFrame(
        {
            "Open": [103.0, 102.0, 101.0, 101.0, 93.0, 92.0, 93.0, 94.0, 95.0, 96.0],
            "High": [104.0, 103.0, 102.0, 102.0, 94.0, 94.0, 95.0, 96.0, 97.0, 97.0],
            "Low": [101.0, 100.0, 100.0, 100.0, 91.0, 90.0, 91.0, 92.0, 93.0, 94.0],
            "Close": [102.0, 101.0, 100.0, 101.0, 92.0, 91.0, 93.0, 94.0, 95.0, 96.0],
            "Volume": np.full(10, 10000),
        },
        index=dates,
    )
    unfilled, recent_filled = detect_downside_gaps(df_unfilled, lookback=15)
    assert unfilled is not None
    assert unfilled.gap_low == 94.0
    assert unfilled.gap_high == 100.0
    assert unfilled.filled is False
    assert recent_filled is None

    # 最後一天大漲 High=101 回補缺口 94~100
    df_filled = df_unfilled.copy()
    df_filled.iloc[-1, df_filled.columns.get_loc("High")] = 101.0
    df_filled.iloc[-1, df_filled.columns.get_loc("Close")] = 100.5
    unfilled2, recent_filled2 = detect_downside_gaps(df_filled, lookback=15)
    assert unfilled2 is None
    assert recent_filled2 is not None
    assert recent_filled2.filled is True
    assert recent_filled2.gap_high == 100.0


def test_rebound_radar_stages():
    dates = pd.date_range("2026-10-01", periods=30, freq="B")
    # 1. 持續急殺破底 -> 禁止接刀
    crash_close = np.linspace(120, 80, 30)
    df_crash = pd.DataFrame(
        {
            "Open": crash_close + 1.0,
            "High": crash_close + 1.5,
            "Low": crash_close - 1.5,
            "Close": crash_close,
            "Volume": np.full(30, 10000),
        },
        index=dates,
    )
    sig_crash = analyze_rebound_setup(df_crash, "TEST", "Test", "TW", 1_000_000)
    assert "禁止接刀" in sig_crash.rebound_stage
    assert sig_crash.rebound_score <= 25.0

    # 2. 跌深後 3 天止穩不破低 + 站上 5MA -> 第2階起跑，且半倉風險上限 0.75%
    base_close = np.concatenate([np.linspace(120, 85, 25), np.array([86, 86.5, 88, 89.5, 91])])
    df_rebound = pd.DataFrame(
        {
            "Open": base_close - 0.5,
            "High": base_close + 0.8,
            "Low": base_close - 0.8,
            "Close": base_close,
            "Volume": np.concatenate([np.full(27, 10000), np.full(3, 18000)]),
        },
        index=dates,
    )
    sig_rb = analyze_rebound_setup(df_rebound, "2330.TW", "台積電", "TW", 1_000_000)
    assert "第2階" in sig_rb.rebound_stage or "第3階" in sig_rb.rebound_stage
    assert sig_rb.above_ma5 is True
    assert sig_rb.stop_loss_price < sig_rb.latest_close < sig_rb.target_1
    # 半倉上限驗證：最多投入 20% = 200,000 元
    assert sig_rb.suggested_half_shares * sig_rb.latest_close <= 200_000.0 + sig_rb.latest_close


def test_false_breakdown_once_rule():
    dates = pd.date_range("2026-10-01", periods=35, freq="B")
    df_base = pd.DataFrame(
        {
            "Open": np.full(35, 103.0),
            "High": np.full(35, 105.0),
            "Low": np.full(35, 101.5),
            "Close": np.full(35, 104.0),
            "Volume": np.full(35, 10000.0),
        },
        index=dates,
    )
    # Index 10 建立關鍵長下影線支撐 (Low=98.0, 下影線比例 0.75)
    df_base.iloc[10, df_base.columns.get_loc("Open")] = 103.0
    df_base.iloc[10, df_base.columns.get_loc("High")] = 104.0
    df_base.iloc[10, df_base.columns.get_loc("Low")] = 98.0
    df_base.iloc[10, df_base.columns.get_loc("Close")] = 102.5

    # A. 第 1 次低量跌破 98.0 (Volume=5000)
    df_a = df_base.copy()
    df_a.iloc[-1, df_a.columns.get_loc("Open")] = 98.5
    df_a.iloc[-1, df_a.columns.get_loc("High")] = 99.0
    df_a.iloc[-1, df_a.columns.get_loc("Low")] = 96.5
    df_a.iloc[-1, df_a.columns.get_loc("Close")] = 97.0
    df_a.iloc[-1, df_a.columns.get_loc("Volume")] = 5000.0
    res_a = detect_support_and_false_breakdown(df_a, lookback=60)
    assert res_a["key_support_price"] == 98.0
    assert "長下影線支撐" in res_a["support_source"]
    assert res_a["breakdown_count"] == 1
    assert res_a["is_low_vol_false_breakdown"] is True
    assert res_a["is_confirmed_breakdown"] is False

    # B. 第 1 次低量跌破 -> 站回 -> 第 2 次再度跌破 (違反限一次鐵律)
    df_b = df_base.copy()
    df_b.iloc[-3, df_b.columns.get_loc("Close")] = 97.0
    df_b.iloc[-3, df_b.columns.get_loc("Low")] = 96.5
    df_b.iloc[-3, df_b.columns.get_loc("Volume")] = 5000.0
    df_b.iloc[-2, df_b.columns.get_loc("Close")] = 99.5
    df_b.iloc[-1, df_b.columns.get_loc("Close")] = 97.0
    df_b.iloc[-1, df_b.columns.get_loc("Low")] = 96.5
    df_b.iloc[-1, df_b.columns.get_loc("Volume")] = 5000.0
    res_b = detect_support_and_false_breakdown(df_b, lookback=60)
    assert res_b["breakdown_count"] == 2
    assert res_b["is_confirmed_breakdown"] is True

    # C. 第 1 次帶量真跌破 (Volume=25000)
    df_c = df_base.copy()
    df_c.iloc[-1, df_c.columns.get_loc("Close")] = 97.0
    df_c.iloc[-1, df_c.columns.get_loc("Low")] = 96.5
    df_c.iloc[-1, df_c.columns.get_loc("Volume")] = 25000.0
    res_c = detect_support_and_false_breakdown(df_c, lookback=60)
    assert res_c["breakdown_count"] == 1
    assert res_c["is_confirmed_breakdown"] is True


def test_ma60_resistance_and_exit_verdict_rules():
    dates = pd.date_range("2026-08-01", periods=70, freq="B")
    # 前 50 天從 145 下滑到 100，之後維持在 100~110 間，讓 SMA_60 持續下彎且現價接近 SMA_60 下緣
    closes = np.concatenate([np.linspace(145.0, 100.0, 50), np.linspace(101.0, 114.0, 20)])
    df = pd.DataFrame(
        {
            "Open": closes - 0.5,
            "High": closes + 1.0,
            "Low": closes - 1.0,
            "Close": closes,
            "Volume": np.full(70, 12000.0),
        },
        index=dates,
    )
    # 動態將最後一天 Close 調整為略低於當前估算之 SMA_60 約 1.5%
    ma60_est = float(df["Close"].iloc[-60:].mean())
    df.iloc[-1, df.columns.get_loc("Close")] = round(ma60_est * 0.985, 2)
    ma60_res = detect_ma60_resistance(df)
    assert ma60_res["is_ma60_down"] is True
    assert ma60_res["hit_ma60_resistance"] is True
    assert "減碼 40%" in ma60_res["alert"]

    pos = {"symbol": "2330.TW", "shares": 1000, "avg_cost": 105.0, "mode": "短線模式"}
    v_trim = evaluate_exit_verdict(
        pos=pos,
        latest_price=112.0,
        sma10=110.0,
        sma50=111.0,
        swing_low=100.0,
        weinstein_stage="第三階段（做頭）",
        risk_light="綠燈",
        is_over_exposed=False,
        ma60_resistance_hit=True,
        sma60=114.0,
    )
    assert v_trim.action == "📉 季線反壓建議減倉4成"
    assert v_trim.suggested_sell_shares == 400

    v_fb1 = evaluate_exit_verdict(
        pos=pos,
        latest_price=99.0,
        sma10=102.0,
        sma50=105.0,
        swing_low=100.0,
        weinstein_stage="第三階段（做頭）",
        risk_light="綠燈",
        is_over_exposed=False,
        vol_ratio=0.6,
        breakdown_count=1,
    )
    assert "低量假跌破" in v_fb1.action
    assert v_fb1.suggested_sell_shares == 0

    v_fb2 = evaluate_exit_verdict(
        pos=pos,
        latest_price=99.0,
        sma10=102.0,
        sma50=105.0,
        swing_low=100.0,
        weinstein_stage="第三階段（做頭）",
        risk_light="綠燈",
        is_over_exposed=False,
        vol_ratio=0.6,
        breakdown_count=2,
    )
    assert v_fb2.action == "🚨 立即停損出場"
    assert v_fb2.suggested_sell_shares == 1000


def test_resilient_leader_and_multi_bottom():
    dates = pd.date_range("2026-09-01", periods=45, freq="B")
    closes = np.full(45, 108.0)
    lows = np.full(45, 106.0)
    highs = np.full(45, 110.0)
    opens = np.full(45, 107.0)
    # 3 次明顯回測 100.0 的三重底（間隔 >= 4 天）
    for idx in (8, 20, 32):
        lows[idx] = 100.0
        closes[idx] = 103.5
        opens[idx] = 104.0
        highs[idx] = 105.0
    # 最後 5 天守穩在 104~106
    closes[-5:] = np.array([103.0, 103.5, 104.0, 105.0, 106.0])
    lows[-5:] = np.array([102.0, 102.5, 103.0, 104.0, 105.0])

    df = pd.DataFrame(
        {
            "Open": opens,
            "High": highs,
            "Low": lows,
            "Close": closes,
            "Volume": np.full(45, 10000.0),
        },
        index=dates,
    )
    sup = detect_support_and_false_breakdown(df, lookback=60)
    assert sup["bottom_touches"] >= 3
    assert "三重底" in sup["bottom_pattern"] or "多重底" in sup["bottom_pattern"]

    sig = analyze_rebound_setup(df, "2330.TW", "台積電", "TW", 1_000_000, market_weak=True)
    assert sig.is_resilient_leader is True
    assert any("抗跌領頭羊" in r for r in sig.reasons)


def test_twse_mis_channel_and_parser():
    assert to_twse_mis_channel("^TWII") == "tse_t00.tw"
    assert to_twse_mis_channel("2330.TW") == "tse_2330.tw"
    assert to_twse_mis_channel("2330") == "tse_2330.tw"
    assert to_twse_mis_channel("6488.TWO") == "otc_6488.tw"
    assert to_twse_mis_channel("NVDA") is None

    # 正常盤中成交解析與五檔買賣
    item = {
        "n": "台積電",
        "z": "1065.0000",
        "y": "1050.0000",
        "o": "1055.0000",
        "h": "1070.0000",
        "l": "1050.0000",
        "v": "15234",
        "b": "1060.0_1055.0_1050.0_",
        "g": "120_85_200_",
        "a": "1065.0_1070.0_",
        "f": "45_90_",
        "d": "20261214",
        "t": "09:15:30",
    }
    q = parse_twse_mis_item(item, "2330.TW")
    assert q is not None
    assert q.price == 1065.0
    assert q.change == 15.0
    assert q.volume_lots == 15234
    assert q.trade_date == "2026-12-14"
    assert q.is_estimated is False
    assert q.best_bids[0] == (1060.0, 120)
    assert q.best_asks[0] == (1065.0, 45)

    # 試撮或暫無成交 (z="-") 退回買賣一檔均價
    item_est = dict(item)
    item_est["z"] = "-"
    item_est["b"] = "1060.0_"
    item_est["a"] = "1064.0_"
    q_est = parse_twse_mis_item(item_est, "2330.TW")
    assert q_est is not None
    assert q_est.price == 1062.0
    assert q_est.is_estimated is True


def test_merge_realtime_into_history():
    dates = pd.date_range("2026-12-10", periods=3, freq="B")  # Thu, Fri, Mon(12/14)
    df = pd.DataFrame(
        {
            "Open": [1000.0, 1020.0, 1040.0],
            "High": [1015.0, 1030.0, 1045.0],
            "Low": [995.0, 1010.0, 1035.0],
            "Close": [1010.0, 1025.0, 1042.0],
            "Volume": [10_000_000.0, 11_000_000.0, 5_000_000.0],
        },
        index=dates,
    )
    # 同日更新 (2026-12-14)
    q_same = RealtimeQuote(
        symbol="2330.TW",
        name="台積電",
        price=1055.0,
        prev_close=1025.0,
        change=30.0,
        change_pct=2.93,
        open_price=1040.0,
        high_price=1058.0,
        low_price=1032.0,
        volume_lots=12500,
        trade_date="2026-12-14",
    )
    merged_same = merge_realtime_into_history(df, q_same)
    assert len(merged_same) == 3
    assert merged_same["Close"].iloc[-1] == 1055.0
    assert merged_same["High"].iloc[-1] == 1058.0
    assert merged_same["Low"].iloc[-1] == 1032.0
    assert merged_same["Volume"].iloc[-1] == 12_500_000.0

    # 跨日新增今日 K 棒 (2026-12-15)
    q_next = RealtimeQuote(
        symbol="2330.TW",
        name="台積電",
        price=1068.0,
        prev_close=1055.0,
        change=13.0,
        change_pct=1.23,
        open_price=1060.0,
        high_price=1072.0,
        low_price=1058.0,
        volume_lots=8000,
        trade_date="2026-12-15",
    )
    merged_next = merge_realtime_into_history(merged_same, q_next)
    assert len(merged_next) == 4
    assert merged_next["Close"].iloc[-1] == 1068.0
    assert merged_next["Volume"].iloc[-1] == 8_000_000.0


def test_tw_market_status_hours():
    # 2026-12-14 為週一
    s_open = get_tw_market_status(datetime(2026, 12, 14, 9, 15, 0))
    assert s_open["is_open"] is True
    assert s_open["is_premarket"] is False

    s_pre = get_tw_market_status(datetime(2026, 12, 14, 8, 45, 0))
    assert s_pre["is_open"] is False
    assert s_pre["is_premarket"] is True

    s_closed = get_tw_market_status(datetime(2026, 12, 14, 14, 30, 0))
    assert s_closed["is_open"] is False
    assert s_closed["is_premarket"] is False

    # 2026-12-12 為週六
    s_weekend = get_tw_market_status(datetime(2026, 12, 12, 10, 0, 0))
    assert s_weekend["is_open"] is False
    assert s_weekend["is_premarket"] is False
