@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo =========================================================
echo   ScamShield Edge v1.1 離線反詐騙 AI 守護台
echo   支援：NVIDIA / AMD / Intel GPU 自動加速 或 純 CPU 相容模式
echo =========================================================

if not exist ".venv\Scripts\python.exe" (
    echo [錯誤] 找不到獨立虛擬環境 .venv！
    echo 請先執行：uv venv .venv --python 3.10 ^&^& uv pip install --python .venv\Scripts\python.exe -r requirements.txt
    pause
    exit /b 1
)

if not exist "models\deepfake_v2\model_fp16.onnx" (
    echo [提示] 尚未下載 ONNX AI 模型，正在自動檢查...
    ".venv\Scripts\python.exe" scripts\download_models.py --list
)

echo [啟動中] 正在自動偵測本機硬體並載入離線模型（約 5 秒後自動開啟瀏覽器）...
echo          ※ 使用完畢請直接關閉本視窗即可停止服務 ※
start "" cmd /c "timeout /t 5 /nobreak >nul && start http://127.0.0.1:8000"
".venv\Scripts\uvicorn.exe" backend.main:app --host 127.0.0.1 --port 8000
pause
