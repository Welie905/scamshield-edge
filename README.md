# ScamShield Edge (v1.0 Commercial Release)

> 2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類參賽專案  
> 專為一般消費級筆電（NVIDIA RTX 3050 4 GB VRAM）設計的**離線輕量化多模態反詐騙與 Agentic AI 自主查證系統**。

## 1,800 次商業級三模態實戰壓力測試成績（RTX 3050 4GB 實機）

| 實戰壓力測試戰場 | 樣本數 | 準確率 | ROC-AUC | Precision / Recall | 誤報率 (FPR) | 平均延遲 | 商業級關鍵結論 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| 視覺 Deepfake 端對端（不重複人臉） | **1,000** | 83.7% | **0.9118** | 91.2% / 74.6% | 7.2% | 43.9 ms | 千次連續壓測顯存漂移 **-10 MB（零洩漏）** |
| 視覺 LINE 壓縮抗干擾（JPEG q=65） | **200** | 84.5% | **0.8992** | 87.9% / 80.0% | 11.0% | 42.4 ms | 模擬 LINE 傳圖壓縮後 AUC 僅降 0.0126 |
| 視覺 INT8 極致輕量（83.3 MB，-75%） | **200** | 85.5% | **0.9050** | 89.0% / 81.0% | 10.0% | 36.0 ms | 模型壓縮 75% 維持高辨識力 |
| 語音防偽（YouTube 真人 vs ElevenLabs/Polly/Hume AI） | **200** | **89.5%** | **0.8873** | 90.7% / 88.0% | **9.0%** | 175.8 ms | 5-Fold Platt 校準（49% → 89.5%，零解碼錯誤） |
| 台灣話術＋釣魚網址對決（100 真詐騙 vs 100 銀行/政府正版） | **200** | **100.0%** | — | 100% / 100% | **0.0%** | 0.25 ms | 100 則高混淆正版通知零誤報 |

## 商業級系統特性
- **獨立原生 Windows 桌面軟體（`ScamShieldEdge.exe`）**：採用 Windows 原生 Edge WebView2（`pywebview`）＋ PyInstaller 打包，**無黑色命令列視窗、無瀏覽器網址列、免裝 Python**，點兩下立即跳出品牌啟動畫面並自動載入離線 AI 引擎，關窗即自動釋放顯存。
- **日常極致易用**：支援全域 **`Ctrl+V` 直接貼上截圖**、**長輩極簡模式／專業鑑識模式一鍵切換**、**本機歷史檢測紀錄與 Excel CSV 匯出**（不存原圖原音）。
- **跨硬體自動相容**：自動偵測 NVIDIA / AMD / Intel DX12 GPU 與純 CPU 筆電，無獨立顯卡亦自動安全降級不閃退。
- **100% 離線零隱私外洩**：視覺雙模型＋Wav2Vec2 語音＋RapidOCR＋Agentic AI 同時常駐 RTX 3050 僅佔 **701 MB / 4096 MB（17.1%）**。
- **生產級安全防護**：內建執行緒安全 DirectML GPU 推論鎖、20/30 MB 檔案安全防護、隱私保護型 JSONL 稽核日誌（`GET /api/audit/recent`）。

## 開發與打包原生 `.exe` 桌面軟體

```powershell
# 直接從原始碼啟動原生桌面視窗（無黑框、自動選埠）
.\.venv\Scripts\python.exe desktop_app.py

# 一鍵打包免安裝可攜式 Windows 桌面軟體（輸出至 dist\ScamShieldEdge\ScamShieldEdge.exe）
.\.venv\Scripts\python.exe scripts\build_windows_exe.py
```

## 重現全部 1,800 次壓力測試

```powershell
.\.venv\Scripts\python.exe scripts\fetch_stress_datasets.py
.\.venv\Scripts\python.exe scripts\stress_vision_1000.py
.\.venv\Scripts\python.exe scripts\stress_audio_200.py
.\.venv\Scripts\python.exe scripts\stress_text_agent_200.py
.\.venv\Scripts\python.exe scripts\verify_w4_agent.py
```
