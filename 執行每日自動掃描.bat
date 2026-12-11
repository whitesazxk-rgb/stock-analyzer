@echo off
cd /d "%~dp0"

if not exist "data" mkdir "data"

echo Running daily stock batch scan and notifications...
".venv\Scripts\python.exe" -X utf8 -m src.batch_scanner --notify > "data\last_scan_report.txt" 2>&1
type "data\last_scan_report.txt"
echo.
echo Done. Report saved to data\last_scan_report.txt
