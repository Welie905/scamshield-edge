# ScamShield Edge

> 2027 智慧創新大賞（Best AI Awards）國內學生組・AI 應用類參賽專案  
> 專為一般消費級筆電（NVIDIA RTX 3050 4 GB VRAM）設計的**離線輕量化多模態反詐騙與 AI 偽造即時守護系統**。

## 核心特色
- **100% 離線輕量化推論（Edge AI）**：透過 ONNX Runtime + DirectML 在一般 4 GB 顯卡筆電即時加速，視訊、語音與聊天截圖無需上傳雲端，兼顧零隱私外洩與零雲端 API 成本。
- **W2 已完成：解析度自適應雙模型視覺偽造偵測**
  - **OpenCV YuNet (`0.22 MB`)**：即時人臉偵測與五官定位裁切。
  - **DeepFakeDetector-v2 FP16 (`163.8 MB`, RTX 3050 GPU `~14 ms`)**：臉部 Deepfake 專精辨識（已修正上游標籤索引對齊問題，實測 Recall 100% / F1 0.909）。
  - **CommunityForensics ViT-Small FP16 (`68.8 MB`, RTX 3050 GPU `~20 ms`)**：CVPR 2025 跨生成器高解析度 AI 合成影像偵測。
  - **可解釋性異常熱力圖**：自動標註臉部框線、風險分數與高頻殘差熱力圖。
  - **總顯存佔用**：雙模型常駐僅 **~422 MB / 4096 MB（10.3%）**，端對端平均延遲 **~49.5 ms**。

## 快速啟動

```powershell
# 1. 下載開源 ONNX 模型（YuNet + DeepFake-v2 + CommunityForensics）
.\.venv\Scripts\python.exe scripts\download_models.py --list

# 2. 跑 W2 端對端準確率與 RTX 3050 量化跑分
.\.venv\Scripts\python.exe scripts\verify_w2_e2e.py
.\.venv\Scripts\python.exe scripts\benchmark_w2_vision.py

# 3. 啟動本機 FastAPI 服務
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

## 專案文件
- [零漏項合規與交件清單](./COMPLIANCE_CHECKLIST.md)
- [10 週開發藍圖與系統架構](./ROADMAP_AND_ARCHITECTURE.md)
- [W2 實機量化基準數據](./benchmarks/w2_vision_benchmark.json)
