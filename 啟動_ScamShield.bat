@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ===================================================
echo   ScamShield Edge 正在啟動（RTX 3050 離線加速）...
echo   啟動完成後會自動打開瀏覽器，請勿關閉此視窗。
echo ===================================================
start "" cmd /c "timeout /t 5 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" backend.main:app --host 127.0.0.1 --port 8000
pause
