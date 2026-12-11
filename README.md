# 📈 智慧股票自動分析系統

整合 **線圖技術分析、消息面整理、名人選股／法人追蹤** 與 **短期／長期獲利判斷** 的繁體中文互動式儀表板（支援台股與美股）。

## 功能特色
- **線圖與技術分析**：自動計算 MA5 / 20 / 60 / 200、MACD、RSI(14)、布林通道、ATR 與近 20 日支撐壓力。
- **消息面整理與情緒分析**：彙整 Google News RSS 與 Yahoo Finance 新聞，提供利多／利空分類與評分。
- **名人選股與籌碼追蹤**：
  - **美股**：直接串接美國 SEC EDGAR 公開 API 查詢波克夏（巴菲特）等機構最新 13F-HR 持倉，並自動比對個股是否入榜。
  - **台股**：串接 FinMind 公開資料追蹤近 20 日外資、投信、自營商買賣超。
- **短期與長期獲利判斷**：區分短線動能（含 ATR 停損／目標價）與長線基本面估值，支援選填 `GEMINI_API_KEY` 產出 AI 深度研究備忘錄（未填寫時自動以純量化規則模式運作）。

## 快速啟動

1. **安裝依賴套件**（建議使用虛擬環境）：
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

2. **啟動網頁儀表板**：
   ```powershell
   streamlit run app.py
   ```

3. **執行單元測試**：
   ```powershell
   pytest
   ```
