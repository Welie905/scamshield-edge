# ScamShield Edge (v2.1 Commercial Championship Release)

> **2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類參賽專案**  
> 專為一般消費級筆電（支援全品牌 NVIDIA／AMD／Intel 顯卡與無獨顯純 CPU 自動偵測降級）設計的**100% 離線多模態反詐騙 × 自研 Meta-Fusion ONNX × Agentic AI 自主查證系統**。

## 4,100 次跨資料集商業級實戰壓力測試成績（含 95% Wilson 信賴區間）

| 實戰壓力測試戰場 | 樣本數 | 準確率 (95% CI) | ROC-AUC | Precision / Recall | 誤報率 (FPR) | 平均延遲 / 規模 | 商業級關鍵結論 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **視覺 Meta-Fusion（5-Fold 交叉驗證）** | **1,000** | 88.2% (±1.99%) | **0.9568** | 89.3% / 86.8% | 10.4% | 3.4 KB (+0MB) | 較單模型 AUC **+0.0456**、召回率 **+8.6%** |
| **視覺全新千張完全未見盲測（Holdout）** | **1,000** | **91.3% (±1.75%)** | **0.9709** | **92.9% / 89.4%** | **6.8%** | 149.6 ms | 100% 未參與訓練盲測，**VRAM 漂移 0.0 MB（零洩漏）** |
| 視覺 LINE 壓縮抗干擾（JPEG q=65） | **200** | 84.5% | **0.8992** | 87.9% / 80.0% | 11.0% | 42.4 ms | 模擬 LINE 傳圖壓縮後 AUC 僅降 0.0126 |
| 視覺 INT8 極致輕量（83.3 MB，-75%） | **200** | 85.5% | **0.9050** | 89.0% / 81.0% | 10.0% | 36.0 ms | 模型壓縮 75% 維持高辨識力 |
| 視覺跨生成器診斷（FaceForensics++ 影片換臉） | **600** | 55.5% | **0.7120** | — | — | 21.8 ms | 實證單模態壓縮域漂移，確立多模態 Agentic 融合必要性 |
| **語音防偽（YouTube 真人 vs ElevenLabs/AI）** | **600** | 79.3% (±3.23%) | **0.8944** | 74.2% / **90.0%** | 31.3% | 184.5 ms | 600 段零重訓跨語者實測、**0 解碼錯誤** |
| **台灣話術＋釣魚網址對決（250 詐騙 vs 250 正版）** | **500** | **100.0% (±0.38%)** | — | **100% / 100%** | **0.0%** | 0.23 ms | 250 則高混淆銀行／醫院／學校／165 正版通知零誤報 |

## v2.1 完整商業級產品功能
- **原創 3.4 KB 輕量 Meta-Fusion ONNX（`models/scamshield_meta_fusion.onnx`）**：自研 24 維純數位訊號鑑識（FFT 方位角各向異性、多尺度 ELA、SRM 高通殘差、RGB CFA 相關性、JPEG 塊效應）＋零顯存 3-View TTA，全新千張盲測達 **91.3% / ROC-AUC 0.9709**。
- **5 幀防抖即時攝影機與視訊會議螢幕守護（Live Guard）**：一鍵開啟攝影機或直接擷取 LINE / Zoom / Google Meet 視窗，內建 **5 幀中位數＋EMA 防抖平滑**、**動作模糊保護**與**連續 3 幀確認警報**，濾除真人做鬼臉與畫面晃動誤報，結束監控自動記錄摘要於歷史日誌。
- **`.mp4 / .webm` 視訊影音雙軌鑑識＋換臉閃爍偵測**：均勻抽幀偵測人臉偽造與時序閃爍異常，並透過內建 `ffmpeg` 分離音軌執行 AI 變聲雙軌交叉驗證。
- **區網 QR 碼手機行動守護中樞（Zero-Install Mobile PWA）**：免安裝手機 App，手機掃描軟體內建 QR Code 即可於同一 Wi-Fi 下傳圖／傳片至本機電腦離線推論，資料全程零上雲。
- **全品牌硬體動態偵測與獨立 `.exe` 桌面軟體**：透過 Windows Registry 即時偵測 NVIDIA / AMD / Intel 顯卡與記憶體，無獨顯筆電自動降級純 CPU 模式；打包為免安裝 `ScamShieldEdge.exe`（無黑框、免 Python、支援 `Ctrl+V` 直接貼圖、長輩極簡模式與 CSV 匯出）。

## 開發、驗證與打包 `.exe`

```powershell
# 直接從原始碼啟動原生桌面視窗
.\.venv\Scripts\python.exe desktop_app.py

# 一鍵打包免安裝可攜式 Windows 桌面軟體（輸出至 dist\ScamShieldEdge\ScamShieldEdge.exe）
.\.venv\Scripts\python.exe scripts\build_windows_exe.py

# 重現全部 4,100 次實測驗證
.\.venv\Scripts\python.exe scripts\train_meta_fusion_onnx.py
.\.venv\Scripts\python.exe scripts\stress_holdout_1000.py
.\.venv\Scripts\python.exe scripts\stress_v21_cross_and_audio600.py
.\.venv\Scripts\python.exe scripts\stress_text_agent_500.py
.\.venv\Scripts\python.exe scripts\verify_v2_championship.py
```
