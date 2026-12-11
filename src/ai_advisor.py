"""AI 綜合分析顧問模組（支援 Gemini API 深度判讀與無 Key 規則降級模式）。"""

import os
from typing import Dict, Optional

from src.cache import cache
from src.decision import ProfitAssessment
from src.news_analysis import NewsSummary
from src.technical import TechnicalResult
from src.tw_strategy import TwQuantAssessment


def _fmt_pct(val: Optional[float]) -> str:
    return f"{val * 100:.2f}%" if isinstance(val, (int, float)) else "查無"


def _fmt_num(val: Optional[float]) -> str:
    return f"{val:.2f}" if isinstance(val, (int, float)) else "查無"


def generate_ai_report(
    symbol: str,
    info: Dict,
    tech: TechnicalResult,
    news: NewsSummary,
    assessment: ProfitAssessment,
    guru_notes: str,
    api_key: str = "",
    tw_quant: Optional[TwQuantAssessment] = None,
) -> tuple[str, bool]:
    """產出繁體中文研究備忘錄；回傳 (報告文字, 是否由 Gemini AI 生成)。"""
    effective_key = (api_key or os.getenv("GEMINI_API_KEY", "")).strip()
    if not effective_key:
        if tw_quant is not None:
            return _tw_rule_based_report(symbol, info, tech, news, guru_notes, tw_quant), False
        return _rule_based_fallback(symbol, info, tech, news, assessment, guru_notes), False

    mode_tag = tw_quant.mode if tw_quant is not None else "US"
    cache_key = f"ai_report:{symbol}:{mode_tag}:{tech.latest_close:.2f}"
    cached_text = cache.get(cache_key)
    if isinstance(cached_text, str) and cached_text.strip():
        return cached_text, True

    try:
        from google import genai

        client = genai.Client(api_key=effective_key)
        if tw_quant is not None:
            prompt = _build_tw_gemini_prompt(symbol, info, tech, news, guru_notes, tw_quant)
        else:
            prompt = _build_us_gemini_prompt(symbol, info, tech, news, assessment, guru_notes)

        last_exc = None
        for model_name in ("gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                )
                text = getattr(response, "text", "") or ""
                if text.strip():
                    cleaned = text.strip()
                    cache.set(cache_key, cleaned, ttl_seconds=1800)
                    return cleaned, True
            except Exception as model_exc:
                last_exc = model_exc
                if "429" not in str(model_exc) and "RESOURCE_EXHAUSTED" not in str(model_exc):
                    raise
        if last_exc is not None:
            raise last_exc
    except Exception as exc:
        fallback = (
            _tw_rule_based_report(symbol, info, tech, news, guru_notes, tw_quant)
            if tw_quant is not None
            else _rule_based_fallback(symbol, info, tech, news, assessment, guru_notes)
        )
        err_msg = str(exc)
        if "429" in err_msg or "RESOURCE_EXHAUSTED" in err_msg:
            notice = "> ⚠️ Gemini API 免費額度已達今日上限（429），已自動切換為量化規則分析報告（所有數據與評分仍可正常使用）。"
        else:
            notice = f"> ⚠️ Gemini API 呼叫失敗（`{err_msg[:180]}`），已自動切換為量化規則分析報告。"
        return f"{notice}\n\n{fallback}", False

    fallback = (
        _tw_rule_based_report(symbol, info, tech, news, guru_notes, tw_quant)
        if tw_quant is not None
        else _rule_based_fallback(symbol, info, tech, news, assessment, guru_notes)
    )
    return fallback, False


def _build_us_gemini_prompt(
    symbol: str,
    info: Dict,
    tech: TechnicalResult,
    news: NewsSummary,
    assessment: ProfitAssessment,
    guru_notes: str,
) -> str:
    headlines = "\n".join(
        f"- [{item.sentiment_label}] {item.title}" for item in news.items[:8]
    ) or "近期無重大新聞資料"
    tech_signals = "\n".join(
        f"- {s['項目']}（{s['狀態']}）：{s['說明']}" for s in tech.signals
    )
    return f"""你是一位專業、客觀且重視風險控管的股票研究分析師，請使用**繁體中文**撰寫一份簡潔明確的研究備忘錄。
請勿保證獲利，並明確指出潛在風險。

【標的資訊】
- 名稱與代碼：{info.get('name', symbol)} ({symbol})
- 產業：{info.get('sector')} / {info.get('industry')}
- 最新收盤價：{tech.latest_close:.2f} {info.get('currency', '')}
- 20日支撐 / 壓力：{tech.support_20d:.2f} / {tech.resistance_20d:.2f}

【技術面訊號（評分 {tech.score}/100）】
{tech_signals}

【近期消息面（評分 {news.overall_score}/100）】
{headlines}

【名人選股 / 法人籌碼】
{guru_notes or "無額外名人或法人加分資訊"}

【系統量化初評】
- 短期獲利評分：{assessment.short_term_score}/100（{assessment.short_term_label}）
- 長期獲利評分：{assessment.long_term_score}/100（{assessment.long_term_label}）
- 參考停損價：{assessment.suggested_stop_loss} / 參考目標價：{assessment.suggested_target}

請依下列四個標題輸出重點分析（條列式、精簡好讀）：
1. **盤勢與消息面核心解讀**
2. **短期操作觀察（數天～數週）**
3. **長期投資價值評估（數季～數年）**
4. **主要風險與觀察指標**
"""


def _build_tw_gemini_prompt(
    symbol: str,
    info: Dict,
    tech: TechnicalResult,
    news: NewsSummary,
    guru_notes: str,
    tw: TwQuantAssessment,
) -> str:
    headlines = "\n".join(
        f"- [{item.sentiment_label}] {item.title}" for item in news.items[:8]
    ) or "查無近期重大新聞"
    dims = "\n".join(
        f"- {d['維度']} ({d['權重']}): {d['分數']:+.1f} 分 — {d['說明']}"
        for d in tw.dimension_scores
    )
    p = tw.position_plan
    return f"""你是「台股專業量化成長操盤手兼資深證券研究分析師」，請嚴格依據下方系統實測數據，使用**繁體中文**與指定結構產出分析報告。
**嚴格原則**：僅能引用下方提供的數據，未提供之數據（例如細部類股成交比重、融資維持率、主力分點、同業財報）必須誠實標註「查無即時數據」，**嚴禁捏造**！每項數據須標註【資料日期｜來源】。

【系統實測數據】
- 標的：{info.get('name', symbol)} ({symbol}) ｜ 產業：{info.get('sector')} / {info.get('industry')}
- 分析模式：{tw.mode} ｜ 資料日期：{tw.data_date}
- 最新收盤：NT$ {tech.latest_close:.2f}【{tw.data_date}｜Yahoo Finance】
- 大盤位階（^TWII）：{tw.market_ctx.index_close}（20MA: {tw.market_ctx.index_ma20}，{tw.market_ctx.status_label}）【{tw.market_ctx.data_date}｜Yahoo Finance】
- 均線大勢：{tw.tech.ma_trend_regime if hasattr(tw, 'tech') else tech.ma_trend_regime}
- 溫斯坦四階段：{tech.weinstein_stage}
- Price Action 結構：{tech.price_structure}（關鍵前低 HL: {tech.key_swing_low:.2f} / 水平壓力: {tech.key_swing_high:.2f}）
- 基本面：PE={_fmt_num(info.get('trailing_pe'))}、PB={_fmt_num(info.get('price_to_book'))}、ROE={_fmt_pct(info.get('roe'))}、營收年增={_fmt_pct(info.get('revenue_growth'))}、殖利率={_fmt_pct(info.get('dividend_yield'))}【{tw.data_date}｜Yahoo Finance】
- 籌碼與法人：{guru_notes or '查無'}【{tw.data_date}｜FinMind】
- ETF 季調狀態：{tw.etf_status}（估算 DTC: {tw.etf_dtc_days} 天）— {tw.etf_note}
- 五維度量化評分：{tw.total_score:+.1f} 分（{tw.score_label}）
{dims}
- 部位試算（總資金 NT$ {p.total_capital:,.0f}、單筆風險 {p.risk_pct}%）：建議買進 {p.suggested_shares:,} 股（{p.suggested_lots:.2f} 張），防守停損 NT$ {p.stop_loss_price:.2f} (-{p.stop_loss_pct:.2f}%)，第一目標 NT$ {p.target_price_1:.2f}，第二目標 NT$ {p.target_price_2:.2f}，盈虧比 {p.risk_reward_ratio}:1（{'達標' if p.meets_rr_rule else '未達 2:1 警示'}）。

【近期新聞】
{headlines}

請嚴格依照下列 Markdown 標題輸出：
### 【綜合結論與行動方針】
### 一、現況（可驗證客觀事實）
### 二、同業競爭比較
### 三、交易規劃與風控矩陣
### 四、專業投資觀點（非投資建議）
並於文末附上台股投資風險免責聲明。
"""


def _tw_rule_based_report(
    symbol: str,
    info: Dict,
    tech: TechnicalResult,
    news: NewsSummary,
    guru_notes: str,
    tw: TwQuantAssessment,
) -> str:
    """無 Gemini API Key 時的台股操盤手標準結構化報告（零捏造）。"""
    p = tw.position_plan
    rr_badge = "✅ 達標 (≥ 2:1)" if p.meets_rr_rule else "⚠️ **未達 2:1 門檻（不建議開倉）**"
    dims_md = "\n".join(
        f"- **{d['維度']}（{d['權重']}）**：`{d['分數']:+.1f}` 分 — {d['說明']}"
        for d in tw.dimension_scores
    )
    headlines_md = "\n".join(
        f"- [{item.sentiment_label}] {item.title}" for item in news.items[:5]
    ) or "- 查無近期重大新聞"

    return f"""### 【綜合結論與行動方針】
- **模式**：`{tw.mode}`
- **多空綜合評分**：`{tw.total_score:+.1f} 分`（**{tw.score_label}**）
- **當前行動建議**：**{tw.action_recommendation}**
- **所屬族群資金定位**：產業屬 `{info.get('sector')} / {info.get('industry')}`；細部類股成交佔比與分點集中度：**查無即時盤後數據**（須待收盤後由 TWSE / 券商分點資料庫補充）。
- **ETF 被動資金狀態**：**{tw.etf_status}**，預估投信胃納天數 `{tw.etf_dtc_days if tw.etf_dtc_days is not None else '查無'} 天`。{tw.etf_note}

---

### 一、現況（可驗證客觀事實）
1. **基本面數據**【{tw.data_date}｜Yahoo Finance】：
   - 本益比 (PE)：`{_fmt_num(info.get('trailing_pe'))}` ｜ 股價淨值比 (PB)：`{_fmt_num(info.get('price_to_book'))}`
   - 股東權益報酬率 (ROE)：`{_fmt_pct(info.get('roe'))}` ｜ 營收年增率：`{_fmt_pct(info.get('revenue_growth'))}` ｜ 殖利率：`{_fmt_pct(info.get('dividend_yield'))}`
   - 單月營收 MoM / 近四季詳細毛利營益率：**查無**（建議至公開資訊觀測站 MOPS 核對最新月營收）。
2. **籌碼與被動資金數據**【{tw.data_date}｜FinMind】：
   - {guru_notes or "查無三大法人資料"}
   - 融資維持率 / 借券賣出 / 主力前三大分點集中度：**查無即時彙總**。
3. **技術結構與階段定位**【{tw.data_date}｜Yahoo Finance】：
   - **大盤位階 (^TWII)**：`{tw.market_ctx.index_close:,.2f}`（20MA：`{tw.market_ctx.index_ma20:,.2f}`，{tw.market_ctx.status_label}）
   - **均線大勢**：{tech.ma_trend_regime}
   - **關鍵價位**：最新收盤 `NT$ {tech.latest_close:,.2f}`、短線水平壓力 `NT$ {tech.key_swing_high:,.2f}`、關鍵前低防守點 (HL) `NT$ {tech.key_swing_low:,.2f}`、結構型態 `{tech.price_structure}`
   - **【技術循環定位】**：目前判定處於 **「{tech.weinstein_stage}」**。
4. **消息與題材面**（情緒評分 `{news.overall_score}/100`）：
{headlines_md}

---

### 二、同業競爭比較
- 本系統目前僅抓取單一輸入標的之即時報價與財報欄位，**查無自動對應之同業即時財報對照表**（為遵守嚴禁捏造原則，不臆測同業數據；後續可於系統擴充同業代碼對照表）。

---

### 三、交易規劃與風控矩陣
* **五維度評分明細**：
{dims_md}
* **進場觸發條件**：{"觀察回測前低 HL 或 50MA 守穩出紅 K 後試單" if "第二階段" in tech.weinstein_stage else "等待右側帶量突破水平壓力 NT$ " + f"{tech.key_swing_high:,.2f}" + " 並確認站穩"}。
* **部位規模試算**（總資金 `NT$ {p.total_capital:,.0f}`、單筆最大風險 `{p.risk_pct}%` = `NT$ {p.max_loss_amount:,.0f}`）：
  - 建議總部位：`{p.suggested_shares:,} 股`（約 `{p.suggested_lots:.2f} 張`）
  - 金字塔建倉：試單 `{p.pyramid_probe_shares:,} 股`（25%）➔ 加碼 `{p.pyramid_add_shares:,} 股`（45%）➔ 乘勝追擊 `{p.pyramid_chase_shares:,} 股`（30%）
* **初始防守停損**：`NT$ {p.stop_loss_price:,.2f}`（潛在單筆回檔 `-{p.stop_loss_pct:.2f}%`，跌破關鍵前低/頸線果斷出場）
* **目標停利價位**：第一目標 `NT$ {p.target_price_1:,.2f}` ｜ 第二目標 `NT$ {p.target_price_2:,.2f}`
* **盈虧比驗證**：`({p.target_price_1:,.2f} - {p.entry_price:,.2f}) / ({p.entry_price:,.2f} - {p.stop_loss_price:,.2f}) = {p.risk_reward_ratio} : 1` ➔ {rr_badge}
* **移動出場線**：{tw.trailing_exit_rule}

---

### 四、專業投資觀點（非投資建議）
- **看多理由**：{tech.ma_trend_regime}；若屬第二階段且投信/外資站在買方，具備波段動能優勢。
- **看空風險**：若跌破關鍵前低 `NT$ {tech.key_swing_low:,.2f}` 將破壞多頭結構轉入洗盤或空頭；若逢 ETF 季調生效前夕爆量需防主力倒貨。
- **關鍵觀察指標**：大盤 20MA 是否守穩、個股 5 日攻擊量能比（目前 `{float(tech.df['Vol_Ratio_5'].iloc[-1]):.2f}x`）與投信連續買賣超變化。

---
※ 免責聲明：本報告僅為公開資訊整理與市場邏輯分析，非投資推薦或買賣建議。台股投資具本金虧損風險，投資人應獨立判斷並自負盈虧。
"""


def _rule_based_fallback(
    symbol: str,
    info: Dict,
    tech: TechnicalResult,
    news: NewsSummary,
    assessment: ProfitAssessment,
    guru_notes: str,
) -> str:
    """無 Gemini API Key 時的美股通用量化規則文字報告。"""
    name = info.get("name", symbol)
    tech_bullets = "\n".join(f"- **{s['項目']}（{s['狀態']}）**：{s['說明']}" for s in tech.signals)
    long_bullets = "\n".join(f"- {r}" for r in assessment.long_term_reasons)

    return f"""### 量化規則綜合研判（目前未啟用 Gemini AI）

**標的**：{name} (`{symbol}`) ｜ **最新收盤**：`{tech.latest_close:.2f}`

#### 1. 線圖與技術面重點（{tech.score}/100）
{tech_bullets}

#### 2. 短期獲利判斷：{assessment.short_term_label}（{assessment.short_term_score}/100）
- 近 20 日支撐參考：`{tech.support_20d:.2f}` ｜ 壓力參考：`{tech.resistance_20d:.2f}`
- 依 14 日 ATR 波動計算之風控參考：停損 `{assessment.suggested_stop_loss:.2f}`、短線目標 `{assessment.suggested_target:.2f}`（風險報酬比約 `1 : {assessment.risk_reward_ratio}`）。

#### 3. 長期獲利判斷：{assessment.long_term_label}（{assessment.long_term_score}/100）
{long_bullets}

#### 4. 消息面與名人/法人動向
- 消息面情緒：**{news.sentiment_label}**（{news.overall_score}/100，利多 {news.pos_count} 則 / 利空 {news.neg_count} 則）。
- 名人/法人摘要：{guru_notes or "尚無特殊追蹤訊號"}

> 💡 若於左側邊欄填入 `GEMINI_API_KEY`，可啟用 AI 自動彙整新聞因果並產出深度投資研究備忘錄。
"""
