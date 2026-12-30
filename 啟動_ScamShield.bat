@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo =========================================================
echo   ScamShield Edge v2.4 離線輕量化多模態反詐騙 AI 守護台
echo   支援：NVIDIA / AMD / Intel GPU 自動加速 或 純 CPU 相容模式
echo =========================================================

if not exist ".venv\Scripts\python.exe" (
    echo [錯誤] 找不到獨立虛擬環境 .venv！
    echo 請先執行：uv venv .venv --python 3.10 ^&^& uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    pause
    exit /b 1
)

if not exist "models\deepfake_v2\model_fp16.onnx" (
    echo [提示] 尚未下載完整離線 ONNX AI 模型，正在自動下載並驗證完整性...
    ".venv\Scripts\python.exe" scripts\download_models.py --ensure-all
    if errorlevel 1 (
        echo [錯誤] 模型下載失敗，請檢查網路連線後重試。
        pause
        exit /b 1
    )
)

echo [啟動中] 預設僅綁定本機安全位址 (127.0.0.1:8000)；如需手機連線請於介面點擊「手機掃碼行動端」動態開啟配對。
echo          ※ 使用完畢請直接關閉本視窗即可停止服務 ※
start "" cmd /c "timeout /t 5 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" backend.main:app --host 127.0.0.1 --port 8000
pause
