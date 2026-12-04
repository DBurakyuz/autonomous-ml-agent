@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Otonom ML Ajan Sistemi baslatiliyor...
.\.venv\Scripts\streamlit.exe run app.py --browser.gatherUsageStats false
pause
