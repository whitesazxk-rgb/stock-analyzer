# ☁️ 跨裝置網頁版部署指南（Streamlit Community Cloud 免費方案）

完成部署後，您將獲得一個專屬網址（例如 `https://your-app-name.streamlit.app`），**不需要開家用電腦，也不用雙擊 `.bat`**，在任何手機、平板或公司電腦的瀏覽器打開就能使用！

---

## 一、 3 分鐘快速部署步驟

### 步驟 1：上傳程式碼到 GitHub（建議設為 Private 私人庫）
1. 登入 [GitHub](https://github.com) 並建立一個新的 Repository（建議勾選 **Private**）。
2. 在本機專案資料夾開啟 PowerShell，依序執行（將 `<您的Repo網址>` 換成 GitHub 提供的網址）：
   ```powershell
   cd D:\AntigravityProjects\stock-analyzer
   git add .
   git commit -m "Initial stock analyzer web app"
   git branch -M main
   git remote add origin <您的Repo網址>
   git push -u origin main
   ```
   > 🛡️ 本專案已內建 `.gitignore`，會自動排除 `.env`、`.venv`、`data/portfolio.json` 與 `data/trade_journal.db`，不會洩漏您的 API Key 或個人持股資料。

### 步驟 2：在 Streamlit Community Cloud 上線
1. 前往 [Streamlit Community Cloud](https://share.streamlit.io) 並用您的 GitHub 帳號登入。
2. 點擊 **「Create app」** ➔ **「Yup, I have an app」**。
3. 選擇剛剛建立的 GitHub Repository、Branch 選 `main`、Main file path 填 `app.py`。
4. 點擊下方 **「Advanced settings...」**，在 **Secrets** 區塊貼上以下設定（填入您自己的金鑰與登入密碼）：
   ```toml
   GEMINI_API_KEY = "AIza您的Gemini金鑰"
   APP_PASSWORD = "設定一組網頁登入密碼（若不設密碼可刪除這行）"
   SEC_USER_AGENT = "StockAnalyzerApp/1.0 (yourname@gmail.com)"

   # 若要在雲端版使用手機推播（選填）
   TELEGRAM_BOT_TOKEN = ""
   TELEGRAM_CHAT_ID = ""
   WEBHOOK_URL = ""
   WEBHOOK_CHANNEL = "discord"
   ```
5. 點擊 **「Deploy!」**，等待約 1～2 分鐘安裝套件，完成後就會產生專屬網址！

---

## 二、 在手機上像 App 一樣使用

* **iPhone (Safari)**：打開專屬網址 ➔ 點擊下方「分享」按鈕 ➔ **「加入主畫面」**。
* **Android (Chrome)**：打開專屬網址 ➔ 點擊右上角「⋮」➔ **「加到主畫面」**。

---

## 三、 雲端免費版的資料保存提醒

* Streamlit Community Cloud 的免費容器在長時間無人使用或重新部署時，容器內的暫存檔案會重置。
* 建議在 **「💼 持股帳本與進退場裁判」** 分頁調整完持股後，點擊底部的 **「⬇️ 匯出持股備份 (JSON)」** 存在手機或雲端硬碟；若未來容器重置，只要用 **「⬆️ 匯入還原持股 JSON」** 就能一秒恢復全部持股紀錄。
