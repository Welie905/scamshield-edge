# ScamShield Edge (v2.0 Championship Release)

> **2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類參賽專案**  
> 專為一般消費級筆電（NVIDIA RTX 3050 4 GB VRAM）設計的**100% 離線多模態反詐騙 × 自研 Meta-Fusion ONNX × Agentic AI 自主查證系統**。

## v2.0 核心原創突破（嚴格 5-Fold 無洩漏 1,000 張不重複人臉消融實驗）

本作品原創設計 **24 維純數位訊號鑑識引擎**（2D-FFT 方位角各向異性、多尺度 ELA q=90/75、SRM 高通雜訊殘差、RGB CFA 感測器去馬賽克相關性、YCbCr 色度雜訊比與 8×8 JPEG 塊效應）＋ **零額外顯存 3-View TTA**，並透過嚴格 5-Fold 交叉驗證訓練且匯出自研輕量 **`models/scamshield_meta_fusion.onnx`（僅 3,486 bytes、額外顯存 0.0 MB）**：

| 5-Fold OOF 消融實驗組合（N=1,000 不重複人臉） | 準確率 | ROC-AUC | Precision | Recall | F1 分數 | 額外顯存 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| C. 純自研 24 維數位訊號鑑識（完全無神經網路） | 69.40% | 0.7678 | 69.25% | 69.80% | 69.52% | 0 MB |
| A. 單一開源視覺骨幹基線（DeepFake-v2 單視角） | 84.80% | 0.9112 | 90.09% | 78.20% | 83.73% | 0 MB |
| B. ＋零顯存 3-View TTA（原圖＋鏡像＋中心裁切） | 87.50% | 0.9447 | 88.03% | 86.80% | 87.41% | 0 MB |
| D. ＋CVPR 2025 CommunityForensics 雙骨幹 | 87.70% | 0.9463 | 88.39% | 86.80% | 87.59% | 0 MB |
| **E. ScamShield v2.0 自研 28 維 Meta-Fusion ONNX（3.4 KB）** | **88.20%** | **0.9568** | **89.30%** | **86.80%** | **88.03%** | **+0.0 MB** |

## 1,800+ 次商業級三模態實戰壓力測試成績（RTX 3050 4GB 實機）

| 實戰壓力測試戰場 | 樣本數 | 準確率 | ROC-AUC | Precision / Recall | 誤報率 (FPR) | 平均延遲 | 商業級關鍵結論 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **v2.0 視覺自研 Meta-Fusion（5-Fold 無洩漏）** | **1,000** | **88.2%** | **0.9568** | 89.3% / 86.8% | 10.4% | 3.4 KB | 較單模型 AUC **+0.0456**、千次顯存漂移 **-10 MB（零洩漏）** |
| 視覺 LINE 壓縮抗干擾（JPEG q=65） | **200** | 84.5% | **0.8992** | 87.9% / 80.0% | 11.0% | 42.4 ms | 模擬 LINE 傳圖壓縮後 AUC 僅降 0.0126 |
| 視覺 INT8 極致輕量（83.3 MB，-75%） | **200** | 85.5% | **0.9050** | 89.0% / 81.0% | 10.0% | 36.0 ms | 模型壓縮 75% 維持高辨識力 |
| 語音防偽（YouTube 真人 vs ElevenLabs/Polly/Hume AI） | **200** | **89.5%** | **0.8873** | 90.7% / 88.0% | **9.0%** | 175.8 ms | 5-Fold Platt 校準（49% → 89.5%，零解碼錯誤） |
| 台灣話術＋釣魚網址對決（100 真詐騙 vs 100 銀行/政府正版） | **200** | **100.0%** | — | 100% / 100% | **0.0%** | 0.25 ms | 100 則高混淆正版通知零誤報 |

## v2.0 完整商業級產品功能
- **`.mp4 / .webm` 視訊影音雙軌鑑識＋換臉閃爍偵測**：均勻抽幀偵測人臉偽造與時序閃爍異常，並透過內建 `ffmpeg` 分離音軌執行 AI 變聲雙軌交叉驗證。
- **即時攝影機與視訊會議螢幕守護（Live Guard）**：一鍵開啟攝影機或直接擷取 LINE / Zoom / Google Meet 視窗，單幀約 35 ms 即時於畫面繪製人臉防偽框與高風險警報。
- **區網 QR 碼手機行動守護中樞（Zero-Install Mobile PWA）**：免安裝手機 App，手機掃描軟體內建 QR Code 即可於同一 Wi-Fi 下傳圖／傳片至本機電腦 RTX 3050 離線推論，資料全程零上雲。
- **獨立原生 Windows 桌面軟體（`ScamShieldEdge.exe`）**：Windows 原生 Edge WebView2（`pywebview`）打包，無黑框、免裝 Python、純 CPU 舊筆電自動安全降級相容，支援 **`Ctrl+V` 直接貼圖**、**長輩極簡模式**與 **Excel CSV 歷史稽核匯出**。
- **Agentic AI 自主查證與台灣 165 六大劇本**：動態調度 9 項離線工具，輸出完整推理軌跡與一鍵 165 報案摘要。

## 開發與打包原生 `.exe` 桌面軟體

```powershell
# 直接從原始碼啟動原生桌面視窗（無黑框、自動選埠、同時啟用區網手機 QR 連線）
.\.venv\Scripts\python.exe desktop_app.py

# 一鍵打包免安裝可攜式 Windows 桌面軟體（輸出至 dist\ScamShieldEdge\ScamShieldEdge.exe）
.\.venv\Scripts\python.exe scripts\build_windows_exe.py
```

## 重現原創 Meta-Fusion ONNX 訓練與 1,800+ 次驗證

```powershell
.\.venv\Scripts\python.exe scripts\train_meta_fusion_onnx.py
.\.venv\Scripts\python.exe scripts\verify_v2_championship.py
.\.venv\Scripts\python.exe scripts\stress_vision_1000.py
.\.venv\Scripts\python.exe scripts\stress_audio_200.py
.\.venv\Scripts\python.exe scripts\stress_text_agent_200.py
.\.venv\Scripts\python.exe scripts\verify_w4_agent.py
```
