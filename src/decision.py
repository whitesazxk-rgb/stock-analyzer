"""短期與長期獲利判斷引擎（整合技術、消息、基本面與名人/法人動向）。"""

from dataclasses import dataclass
from typing import Any, Dict, List

from src.news_analysis import NewsSummary
from src.technical import TechnicalResult


@dataclass
class ProfitAssessment:
    """短期與長期獲利評估結果。"""

    short_term_score: float
    short_term_label: str
    short_term_reasons: List[str]
    suggested_stop_loss: float
    suggested_target: float
    risk_reward_ratio: float

    long_term_score: float
    long_term_label: str
    long_term_reasons: List[str]
    fundamental_score: float


def _score_fundamentals(info: Dict[str, Any], latest_close: float) -> tuple[float, List[str]]:
    """依基本面估值與獲利能力計算 0~100 分數。"""
    score = 50.0
    reasons: List[str] = []

    roe = info.get("roe")
    if isinstance(roe, (int, float)):
        if roe >= 0.18:
            score += 15
            reasons.append(f"ROE 達 {roe * 100:.1f}%，股東權益報酬率優異")
        elif roe >= 0.10:
            score += 6
            reasons.append(f"ROE 為 {roe * 100:.1f}%，獲利體質穩健")
        elif roe < 0:
            score -= 15
            reasons.append(f"ROE 為負 ({roe * 100:.1f}%)，獲利能力待改善")

    rev_growth = info.get("revenue_growth")
    if isinstance(rev_growth, (int, float)):
        if rev_growth >= 0.15:
            score += 12
            reasons.append(f"營收年增率達 {rev_growth * 100:.1f}%，成長動能強")
        elif rev_growth < -0.05:
            score -= 10
            reasons.append(f"營收年減 {abs(rev_growth) * 100:.1f}%，留意衰退壓力")

    pe = info.get("forward_pe") or info.get("trailing_pe")
    if isinstance(pe, (int, float)) and pe > 0:
        if pe <= 18:
            score += 10
            reasons.append(f"本益比約 {pe:.1f} 倍，估值處於合理偏低區間")
        elif pe >= 45:
            score -= 10
            reasons.append(f"本益比達 {pe:.1f} 倍，估值偏高需留意成長是否跟上")
        else:
            reasons.append(f"本益比約 {pe:.1f} 倍，估值屬中等水準")

    high_52w = info.get("fifty_two_week_high")
    low_52w = info.get("fifty_two_week_low")
    if isinstance(high_52w, (int, float)) and isinstance(low_52w, (int, float)) and high_52w > low_52w:
        pos = (latest_close - low_52w) / (high_52w - low_52w)
        if pos <= 0.30:
            score += 6
            reasons.append(f"股價位於 52 週低檔區（相對位置 {pos * 100:.0f}%）")
        elif pos >= 0.90:
            score -= 4
            reasons.append(f"股價接近 52 週高點（相對位置 {pos * 100:.0f}%），追價需注意位階")

    fcf = info.get("free_cashflow")
    if isinstance(fcf, (int, float)):
        if fcf > 0:
            score += 5
            reasons.append("自由現金流為正，財務抗壓性佳")
        else:
            score -= 6
            reasons.append("自由現金流為負，需觀察資本支出與燒錢速度")

    if not reasons:
        reasons.append("目前公開基本面欄位有限，建議搭配財報進一步確認")

    return max(0.0, min(100.0, round(score, 1))), reasons


def evaluate_profit_potential(
    tech: TechnicalResult,
    news: NewsSummary,
    info: Dict[str, Any],
    smart_money_bonus: float = 0.0,
    smart_money_note: str = "",
) -> ProfitAssessment:
    """綜合計算短期與長期獲利評分與風控點位。"""
    # --- 短期獲利判斷 (數天 ~ 數週) ---
    # 技術面 55% + 消息面 25% + 籌碼/量能動能 20%
    momentum_base = 50.0 + smart_money_bonus
    momentum_base = max(0.0, min(100.0, momentum_base))

    short_score = round(
        tech.score * 0.55 + news.overall_score * 0.25 + momentum_base * 0.20, 1
    )

    if short_score >= 68:
        short_label = "短線偏多（具動能機會）"
    elif short_score >= 45:
        short_label = "短線中性（區間震盪觀察）"
    else:
        short_label = "短線偏空（建議保守避險）"

    short_reasons: List[str] = [
        f"技術面評分 {tech.score}/100，近期支撐約 {tech.support_20d:.2f}、壓力約 {tech.resistance_20d:.2f}",
        f"消息面評分 {news.overall_score}/100（利多 {news.pos_count} 則 / 利空 {news.neg_count} 則）",
    ]
    if smart_money_note:
        short_reasons.append(smart_money_note)

    # 依據 ATR 計算風控點位
    atr = tech.atr_14 if tech.atr_14 > 0 else tech.latest_close * 0.02
    stop_loss = max(0.01, round(tech.latest_close - 2.0 * atr, 2))
    target_price = round(tech.latest_close + 3.0 * atr, 2)
    risk = max(0.01, tech.latest_close - stop_loss)
    reward = max(0.0, target_price - tech.latest_close)
    rr_ratio = round(reward / risk, 2)

    # --- 長期獲利判斷 (數季 ~ 數年) ---
    fund_score, fund_reasons = _score_fundamentals(info, tech.latest_close)
    long_trend_score = 65.0 if tech.latest_close > float(tech.df.iloc[-1]["SMA_200"]) else 40.0
    guru_score = max(0.0, min(100.0, 50.0 + smart_money_bonus))

    long_score = round(
        fund_score * 0.55 + (long_trend_score * 0.6 + news.overall_score * 0.4) * 0.25 + guru_score * 0.20,
        1,
    )

    if long_score >= 68:
        long_label = "長線具配置價值"
    elif long_score >= 48:
        long_label = "長線體質穩健（可等拉回分批）"
    else:
        long_label = "長線基本面/趨勢偏弱（需謹慎）"

    return ProfitAssessment(
        short_term_score=short_score,
        short_term_label=short_label,
        short_term_reasons=short_reasons,
        suggested_stop_loss=stop_loss,
        suggested_target=target_price,
        risk_reward_ratio=rr_ratio,
        long_term_score=long_score,
        long_term_label=long_label,
        long_term_reasons=fund_reasons,
        fundamental_score=fund_score,
    )
