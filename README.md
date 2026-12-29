# ScamShield Edge

> 2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類參賽專案  
> 專為一般消費級筆電（NVIDIA RTX 3050 4 GB VRAM）設計的**離線輕量化多模態反詐騙與 Agentic AI 即時守護系統**。

## 核心架構（W1～W4 全後端與 Agentic AI 已完成並通過實測）
- **100% 離線輕量化邊緣推論（Edge AI）**：三模態全載入常駐 RTX 3050 僅佔 **~701 MB / 4096 MB VRAM（17.1%）**，零雲端 API 成本、通話與截圖零外洩。
- **模態 1｜視覺偽造偵測（W2）**：`OpenCV YuNet (0.22 MB)` ＋ `DeepFakeDetector-v2 FP16 (163.8 MB)` ＋ `CommunityForensics ViT-Small FP16 (68.8 MB)`（解析度自適應雙模型融合＋高頻殘差異常熱力圖，實測 Recall 100% / F1 0.909）。
- **模態 2｜離線繁體中文截圖 OCR（W3）**：`RapidOCR (PaddleOCR-v4 ONNX)` 辨識 LINE／投資截圖並自動萃取網址、電話、匯款帳號與五大台灣詐騙話術。
- **模態 3｜離線 AI 偽造語音偵測（W3）**：`Wav2Vec2-base FP16 (180.7 MB)` 反偽造推論＋聲學頻譜異常指標。
- **核心大腦｜Agentic AI 自主查證代理（W4）**：
  - 動態 **Plan → Act → Observe → Reflect → Verdict** 查證循環，依中間觀測自動加派**網域拼寫仿冒鑑定器（Typo-squatting / Homograph / 高風險 TLD）**、**跨模型分歧保護器**與**台灣 165 六大反詐騙劇本知識庫**。
  - 以 **Noisy-OR 跨模態融合＋複合詐騙加權**避免單一正常模態稀釋致命風險，自動產出白話三步防禦建議與**可直接複製的 165 報案通報摘要**。
  - 實測 5 大台灣真實詐騙／正常情境通過率 **5/5（100%）**。

## 快速啟動

```powershell
# 執行各階段實機驗證與跑分
.\.venv\Scripts\python.exe scripts\verify_w2_e2e.py
.\.venv\Scripts\python.exe scripts\verify_w3_multimodal.py
.\.venv\Scripts\python.exe scripts\verify_w4_agent.py

# 啟動本機統一 FastAPI 服務（含 /api/agent/investigate）
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

## 專案文件與實測數據
- [零漏項合規與交件清單](./COMPLIANCE_CHECKLIST.md)
- [10 週開發藍圖與系統架構](./ROADMAP_AND_ARCHITECTURE.md)
- [W2 視覺量化基準數據](./benchmarks/w2_vision_benchmark.json)
- [W3 多模態實機基準數據](./benchmarks/w3_multimodal_benchmark.json)
- [W4 Agentic AI 五大情境實測報告](./benchmarks/w4_agent_benchmark.json)
