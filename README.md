# ScamShield Edge

> 2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類參賽專案  
> 專為一般消費級筆電（NVIDIA RTX 3050 4 GB VRAM）設計的**離線輕量化多模態反詐騙與 AI 偽造即時守護系統**。

## 核心特色（已完成 W1～W3 全三模態離線引擎）
- **100% 離線輕量化推論（Edge AI）**：透過 ONNX Runtime + DirectML 在一般 4 GB 顯卡筆電即時加速，視訊、語音與聊天截圖無需上傳雲端，零隱私外洩、零雲端 API 成本。
- **模態 1｜視覺偽造偵測（W2）**：
  - `OpenCV YuNet (0.22 MB)` 人臉偵測＋高頻殘差異常熱力圖
  - `DeepFakeDetector-v2 FP16 (163.8 MB)` 臉部專精辨識（修正上游標籤索引對齊，實測 Recall 100% / F1 0.909）
  - `CommunityForensics ViT-Small FP16 (68.8 MB)` CVPR 2025 跨生成器高解析度 AI 合成偵測
- **模態 2｜離線繁體中文截圖 OCR 與台灣 165 話術解析（W3）**：
  - `RapidOCR (PaddleOCR-v4 ONNX)` 離線辨識 LINE／假投資截圖，自動萃取可疑短網址／高風險 TLD、電話、匯款帳號與五大台灣詐騙劇本特徵。
- **模態 3｜離線 AI 偽造語音偵測（W3）**：
  - `Wav2Vec2-base FP16 (180.7 MB)` ONNX 語音防偽偵測＋聲學頻譜特徵分析（偵測 AI 變聲／語音克隆）。

## 快速啟動

```powershell
# 1. 驗證 W2 視覺偽造準確率與 RTX 3050 量化跑分
.\.venv\Scripts\python.exe scripts\verify_w2_e2e.py
.\.venv\Scripts\python.exe scripts\benchmark_w2_vision.py

# 2. 驗證 W3 全三模態（視覺 + 語音 + 繁中截圖 OCR）
.\.venv\Scripts\python.exe scripts\verify_w3_multimodal.py

# 3. 啟動本機統一 FastAPI 服務
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

## 專案文件
- [零漏項合規與交件清單](./COMPLIANCE_CHECKLIST.md)
- [10 週開發藍圖與系統架構](./ROADMAP_AND_ARCHITECTURE.md)
- [W2 視覺量化基準數據](./benchmarks/w2_vision_benchmark.json)
- [W3 多模態實機基準數據](./benchmarks/w3_multimodal_benchmark.json)
