@echo off
cd /d "%~dp0"

if not exist "%USERPROFILE%\.streamlit" mkdir "%USERPROFILE%\.streamlit"
if not exist "%USERPROFILE%\.streamlit\credentials.toml" (
    echo [general]>"%USERPROFILE%\.streamlit\credentials.toml"
    echo email = "">>"%USERPROFILE%\.streamlit\credentials.toml"
)

echo Starting Stock Analyzer Dashboard...
echo Local URL: http://localhost:8501
echo Close this window to stop the server.
echo.
".venv\Scripts\streamlit.exe" run app.py --server.port 8501 --browser.gatherUsageStats false
pause
